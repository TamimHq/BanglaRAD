"""
Offline test for the in-browser demo: export models to ONNX (model/export_onnx.py),
then check that web/banglarad.js running on onnxruntime-web (WebAssembly, in Node)
prepares images exactly like Pillow and writes the same reports as PyTorch.

Run:  (cd web && npm install)  then  python tests/test_web.py
"""
import base64
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))

from test_stage_a import check, make_fake_corpus, run_train  # noqa: E402
import export_onnx as ex  # noqa: E402
import predict as pr  # noqa: E402
from network import ReportGenerator  # noqa: E402

b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()  # noqa: E731


def real_size_model(d):
    """Untrained model at the published size (DenseNet-121, d 512, 14 findings)."""
    os.makedirs(d, exist_ok=True)
    itos = ["<pad>", "<bos>", "<eos>", "<unk>"] + [f"w{i}" for i in range(1200)] + ["."]
    a = dict(d_model=512, layers=3, heads=8, dropout=0.1, max_len=60, backbone="densenet121",
             finding_head=True, lang="en", beam=3, no_repeat_ngram=3)
    torch.manual_seed(0)
    m = ReportGenerator(len(itos), 0, 512, 3, 8, 2048, 0.1, 60, "densenet121", False, 14)
    torch.save({"model": m.state_dict(), "epoch": 1, "args": a}, f"{d}/best.pt")
    json.dump(itos, open(f"{d}/vocab.json", "w"))


def main():
    d = tempfile.mkdtemp()
    rng = np.random.default_rng(3)
    # images: sizes and modes the page will meet (real X-rays are ~2000-3000 px grey PNGs)
    images, tensors = [], []
    for w, h, mode in [(2048, 2500, "L"), (640, 480, "RGB"), (256, 256, "L"), (180, 300, "RGB")]:
        arr = rng.integers(0, 256, (h, w, 3 if mode == "RGB" else 1), dtype=np.uint8).squeeze()
        ramp = np.linspace(0.3, 1, w).reshape((1, w) + (1,) * (arr.ndim - 2))
        arr = (arr * ramp).astype(np.uint8)   # some structure
        im = Image.fromarray(arr, mode)
        g256 = pr._grey256(im)
        t = pr.prepare(im).numpy()
        tensors.append(t)
        images.append({"w": w, "h": h, "mode": mode, "rgba": b64(np.asarray(im.convert("RGBA"))),
                       "grey256": b64(g256), "tensor": b64(t)})

    # models: a trained tiny one (real words) and an untrained one at the real size
    make_fake_corpus(d, n=48)
    p, _ = run_train(d, "en", ["--epochs", "20", "--patience", "20", "--min-epochs", "1",
                               "--lr-enc", "3e-3", "--lr-dec", "3e-3", "--dropout", "0",
                               "--label-smoothing", "0", "--finding-head", "--out", f"{d}/tiny"])
    check("tiny model trained", p.returncode == 0)
    real_size_model(f"{d}/real")
    models = []
    for name in ("tiny", "real"):
        b = pr.load(f"{d}/{name}", "cpu")
        cfg = ex.export(b, f"{d}/{name}_onnx")
        cases = []
        for t in tensors + [rng.standard_normal(t.shape).astype(np.float32) for _ in range(2)]:
            with torch.no_grad():
                ids = b.model.generate(torch.from_numpy(t), b.vocab.bos, b.vocab.eos,
                                       max_len=cfg["max_len"], beam=cfg["beam"],
                                       no_repeat_ngram=cfg["no_repeat_ngram"])[0]
                _, lg = b.model.encode(torch.from_numpy(t))
            cases.append({"tensor": b64(t), "ids": ids,
                          "report": pr.readable(b.vocab.decode(ids), b.lang),
                          "probs": torch.sigmoid(lg)[0].tolist()})
        models.append({"name": name, "dir": f"{d}/{name}_onnx", "cases": cases})
    sizes = {f: os.path.getsize(f"{d}/real_onnx/{f}") / 1e6 for f in ("encoder_web.onnx", "decoder_web.onnx")}
    print("real-size download per language:", {k: f"{v:.0f} MB" for k, v in sizes.items()})

    readable = [[t, l, pr.readable(t, l)] for t, l in
                [("the heart is normal . no effusion .", "en"), ("ফুসফুস পরিষ্কার । ইফিউশন নেই ।", "bn"),
                 ("no acute disease", "en"), (". . heart size normal .", "en")]]
    json.dump({"images": images, "models": models, "readable": readable}, open(f"{d}/fx.json", "w"))
    r = subprocess.run(["node", os.path.join(ROOT, "web", "test_parity.mjs"), f"{d}/fx.json"],
                       capture_output=True, text=True, cwd=os.path.join(ROOT, "web"))
    print(r.stdout[-4000:], r.stderr[-2000:])
    check("web parity (node)", r.returncode == 0)
    print("\nall web tests passed")


if __name__ == "__main__":
    main()
