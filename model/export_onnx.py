"""
export_onnx.py
==============
Convert a trained run folder to ONNX for the in-browser demo (web/).

  python model/export_onnx.py --model weights/bn_head_s42 --out onnx/bn_head_s42

Writes
  encoder.onnx       images (1, 2, 3, 224, 224) -> memory (1, M, d), finding probabilities (1, F)
  decoder.onnx       tokens (B, T), memory (B, M, d) -> log-probabilities of the next word (B, V)
  *_web.onnx         the same with weights stored as fp16 and computed in fp32
                     (half the download; what the web page loads)
  config.json        vocabulary, special ids, decoding settings, finding names

Then checks that beam search on the ONNX models (the same algorithm as
web/banglarad.js) writes the same reports as PyTorch, for both decoders.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import predict as pr  # noqa: E402
from dataset import FINDING_NAMES  # noqa: E402


class EncoderPart(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, images):
        memory, logits = self.m.encode(images)
        if logits is None:
            logits = torch.zeros(images.size(0), 1)
        return memory, torch.sigmoid(logits)


class DecoderPart(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, tokens, memory):
        return F.log_softmax(self.m.decode(tokens, memory)[:, -1].float(), -1)


def export(bundle, out):
    os.makedirs(out, exist_ok=True)
    m = bundle.model.cpu().eval()
    x = torch.randn(1, 2, 3, 224, 224)
    with torch.no_grad():
        memory, _ = m.encode(x)
    kw = dict(opset_version=18, dynamo=True, external_data=False, verbose=False)
    torch.onnx.export(EncoderPart(m).eval(), (x,), f"{out}/encoder.onnx", input_names=["images"],
                      output_names=["memory", "find_probs"], **kw)
    tok = torch.full((3, 5), bundle.vocab.bos, dtype=torch.long)
    beams, length = torch.export.Dim("beams", min=1, max=8), torch.export.Dim("length", min=1, max=128)
    torch.onnx.export(DecoderPart(m).eval(), (tok, memory.repeat(3, 1, 1)), f"{out}/decoder.onnx",
                      input_names=["tokens", "memory"], output_names=["logp"],
                      dynamic_shapes=({0: beams, 1: length}, {0: beams}), **kw)
    for part in ("encoder", "decoder"):
        fp16_weights(f"{out}/{part}.onnx", f"{out}/{part}_web.onnx")
    a, v = bundle.args, bundle.vocab
    cfg = {"lang": bundle.lang, "itos": v.itos, "bos": v.bos, "eos": v.eos, "pad": v.pad,
           "max_len": a.get("max_len", 60), "beam": a.get("beam", 3),
           "no_repeat_ngram": a.get("no_repeat_ngram", 3), "length_alpha": 1.0,
           "finding_names": FINDING_NAMES if bundle.has_head else [],
           "memory_len": int(memory.size(1)), "d_model": int(memory.size(2))}
    with open(f"{out}/config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False)
    return cfg


def fp16_weights(src, dst, min_size=1024):
    """Store large float weights as fp16, each followed by a Cast back to fp32,
    so the arithmetic stays fp32 (the browser's CPU backend has no fast fp16)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(src)
    g = m.graph
    keep, casts = [], []
    for t in g.initializer:
        if t.data_type == TensorProto.FLOAT and int(np.prod(t.dims)) >= min_size:
            w = numpy_helper.to_array(t).astype(np.float16)
            keep.append(numpy_helper.from_array(w, t.name + "_fp16"))
            casts.append(helper.make_node("Cast", [t.name + "_fp16"], [t.name], to=TensorProto.FLOAT))
        else:
            keep.append(t)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


# --- beam search over ONNX sessions: a line-by-line twin of web/banglarad.js ----------

def onnx_generate(enc, dec, cfg, images):
    memory, probs = enc.run(None, {"images": images})
    k, v = cfg["beam"], len(cfg["itos"])
    bos, eos, pad, n = cfg["bos"], cfg["eos"], cfg["pad"], cfg["no_repeat_ngram"]
    seqs = [[bos] for _ in range(k)]
    scores = [0.0] + [-np.inf] * (k - 1)
    done, lengths = [False] * k, [0] * k
    mem = np.repeat(memory, k, 0)
    for _ in range(cfg["max_len"] + 1):
        logp = dec.run(None, {"tokens": np.array(seqs, dtype=np.int64), "memory": mem})[0]
        logp = logp.astype(np.float64)
        logp[:, [bos, pad]] = -np.inf
        for i, row in enumerate(seqs):
            if n and len(row) >= n:
                prefix = row[-(n - 1):]
                for j in range(len(row) - n + 1):
                    if row[j:j + n - 1] == prefix:
                        logp[i, row[j + n - 1]] = -np.inf
            if done[i]:
                logp[i] = -np.inf
                logp[i, eos] = 0.0
        cand = (np.array(scores)[:, None] + logp).ravel()
        top = np.argsort(-cand, kind="stable")[:k]
        nb, nt = top // v, top % v
        seqs = [seqs[b] + [int(t)] for b, t in zip(nb, nt)]
        lengths = [lengths[b] if done[b] else lengths[b] + 1 for b in nb]
        done = [done[b] or t == eos for b, t in zip(nb, nt)]
        scores = [float(cand[i]) for i in top]
        if all(done):
            break
    norm = [s / max(L, 1) ** cfg["length_alpha"] for s, L in zip(scores, lengths)]
    row = seqs[int(np.argmax(norm))][1:]
    return (row[:row.index(eos)] if eos in row else row), probs[0]


def check(bundle, out, cfg, inputs):
    import onnxruntime as ort
    res = {}
    for kind in ("", "_web"):
        name = f"encoder{kind}.onnx + decoder{kind}.onnx"
        enc = ort.InferenceSession(f"{out}/encoder{kind}.onnx")
        dec = ort.InferenceSession(f"{out}/decoder{kind}.onnx")
        same, probs_err = 0, 0.0
        for x in inputs:
            with torch.no_grad():
                ref = bundle.model.generate(torch.from_numpy(x), bundle.vocab.bos, bundle.vocab.eos,
                                            max_len=cfg["max_len"], beam=cfg["beam"],
                                            no_repeat_ngram=cfg["no_repeat_ngram"])[0]
                _, logits = bundle.model.encode(torch.from_numpy(x))
            got, p = onnx_generate(enc, dec, cfg, x)
            same += got == ref
            if logits is not None:
                probs_err = max(probs_err, float(np.abs(torch.sigmoid(logits)[0].numpy() - p).max()))
        res[name] = (same, len(inputs), probs_err)
        mb = sum(os.path.getsize(f"{out}/{p}{kind}.onnx") for p in ("encoder", "decoder")) / 1e6
        print(f"{name:34s} same report as PyTorch: {same}/{len(inputs)} | "
              f"finding probabilities max difference {probs_err:.1e} | {mb:.0f} MB")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="run folder with best.pt and vocab.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", nargs="*", default=[],
                    help="X-ray files for the check (frontal only); random noise if none")
    a = ap.parse_args()
    bundle = pr.load(a.model, "cpu")
    cfg = export(bundle, a.out)
    if a.images:
        inputs = [pr.prepare(p).numpy() for p in a.images]
    else:
        g = np.random.default_rng(0)
        inputs = [g.standard_normal((1, 2, 3, 224, 224)).astype(np.float32) for _ in range(5)]
    check(bundle, a.out, cfg, inputs)


if __name__ == "__main__":
    main()
