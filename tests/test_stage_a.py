"""
Offline tests for model/: text cleaning, vocabulary, beam search, and a
2-epoch CPU training run on fake images.

Run:  python tests/test_stage_a.py
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "model")
sys.path.insert(0, MODEL)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from network import ReportGenerator  # noqa: E402
from text import Vocab, clean_report  # noqa: E402


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        raise SystemExit(1)


def test_text():
    check("english cleaned",
          clean_report("The heart is normal. Nodule 2.5 cm, stable.") ==
          "the heart is normal . nodule 2.5 cm stable .")
    check("xxxx kept by default", "xxxx" in clean_report("XXXX are intact."))
    check("xxxx can be dropped", "xxxx" not in clean_report("XXXX are intact.", keep_xxxx=False))
    check("bengali sentence ends unified",
          clean_report("ফুসফুস পরিষ্কার। ইফিউশন নেই .", "bn") == "ফুসফুস পরিষ্কার । ইফিউশন নেই ।")
    check("list numbers removed", clean_report("১. বুক। ২. নেগেটিভ।", "bn") == "বুক । নেগেটিভ ।")
    check("missing text is empty", clean_report(float("nan")) == "")
    v = Vocab.build(["a b c .", "a b .", "a ."], min_freq=2)
    check("vocab keeps frequent words", "a" in v.stoi and "b" in v.stoi and "c" not in v.stoi)
    check("encode/decode round trip", v.decode(v.encode("a b z .", 10)) == "a b <unk> .")
    check("encode cuts long reports", len(v.encode("a " * 50, 5)) == 7)


def test_generate():
    torch.manual_seed(0)
    m = ReportGenerator(20, 0, d_model=32, layers=1, heads=2, ff=64, max_len=30,
                        backbone="tiny", pretrained=False).eval()
    imgs = torch.randn(3, 2, 3, 64, 64)
    for beam in (1, 3):
        out = m.generate(imgs, bos=1, eos=2, max_len=12, beam=beam, no_repeat_ngram=3)
        check(f"beam {beam}: one output per study", len(out) == 3)
        check(f"beam {beam}: no special tokens, max length kept",
              all(1 not in o and 2 not in o and len(o) <= 13 for o in out))
        trigrams = [tuple(o[i:i + 3]) for o in out for i in range(len(o) - 2)]
        per = [[tuple(o[i:i + 3]) for i in range(len(o) - 2)] for o in out]
        check(f"beam {beam}: no repeated trigram", all(len(p) == len(set(p)) for p in per))
        del trigrams
    logits, fl = m(imgs, torch.randint(3, 20, (3, 9)))
    check("teacher forcing shape", logits.shape == (3, 8, 20) and fl is None)
    h = ReportGenerator(20, 0, d_model=32, layers=1, heads=2, ff=64, max_len=30,
                        backbone="tiny", pretrained=False, n_findings=14).eval()
    logits, fl = h(imgs, torch.randint(3, 20, (3, 9)))
    check("finding head: logits per finding", fl.shape == (3, 14) and logits.shape == (3, 8, 20))
    mem, _ = h.encode(imgs)
    check("finding head: 14 extra memory tokens", mem.shape[1] == 2 * 49 + 14)
    check("finding head: generation works", len(h.generate(imgs, 1, 2, max_len=8, beam=2)) == 3)


def make_fake_corpus(d, n=36):
    """Bright images get 'cardiomegaly', dark ones 'normal' reports."""
    img_dir = os.path.join(d, "images")
    os.makedirs(img_dir)
    rows = []
    rng = np.random.default_rng(0)
    for i in range(n):
        sick = i % 2 == 0
        for view in ("f", "l"):
            arr = rng.integers(0, 60, (80, 80)).astype(np.uint8) + (150 if sick else 0)
            Image.fromarray(arr).save(os.path.join(img_dir, f"{i}_{view}.png"))
        split = "train" if i < 24 else ("val" if i < 30 else "test")
        en = ("The heart is enlarged. Mild cardiomegaly. No effusion." if sick
              else "The heart is normal. The lungs are clear. No effusion.")
        bn = ("হৃদপিণ্ড বড়। হালকা কার্ডিওমেগালি। ইফিউশন নেই।" if sick
              else "হৃদপিণ্ড স্বাভাবিক। ফুসফুস পরিষ্কার। ইফিউশন নেই।")
        rows.append({"uid": i, "split": split, "frontal_filename": f"{i}_f.png",
                     "frontal_path": os.path.join(img_dir, f"{i}_f.png"),
                     "lateral_filenames": f"{i}_l.png" if i % 5 else "",
                     "findings": en, "findings_bn": bn,
                     "bn_status": "accepted" if i % 7 else "needs_review"})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(d, "manifest.csv"), index=False)
    df.to_csv(os.path.join(d, "manifest_bn.csv"), index=False)
    return df


def run_train(d, lang, extra=()):
    out = os.path.join(d, f"run_{lang}")
    cmd = [sys.executable, os.path.join(MODEL, "train.py"), "--lang", lang,
           "--manifest", os.path.join(d, "manifest.csv" if lang == "en" else "manifest_bn.csv"),
           "--out", out, "--backbone", "tiny", "--no-pretrained", "--epochs", "2",
           "--batch-size", "4", "--d-model", "32", "--layers", "1", "--heads", "2",
           "--min-freq", "1", "--workers", "0", "--device", "cpu", *extra]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout[-1500:])
    if p.returncode:
        print(p.stderr[-3000:])
    return p, out


def test_training():
    d = tempfile.mkdtemp()
    make_fake_corpus(d)
    p, out = run_train(d, "en")
    check("english training runs", p.returncode == 0)
    for f in ("best.pt", "vocab.json", "log.csv", "metrics.json", "test_predictions.csv"):
        check(f"{f} written", os.path.isfile(os.path.join(out, f)))
    m = json.load(open(os.path.join(out, "metrics.json")))
    check("test scores present", all(k in m["test"] for k in ("BLEU-4", "ROUGE-L", "CIDEr")))
    check("METEOR computed for English (Java present)", m["test"]["METEOR"] is not None)
    pred = pd.read_csv(os.path.join(out, "test_predictions.csv"))
    check("one prediction per test study", len(pred) == 6)

    p, out = run_train(d, "bn")
    check("bengali training runs", p.returncode == 0)
    check("bengali uses accepted reports only", "accepted Bengali reports" in p.stdout)
    check("image cache reused by the second run", "using cache" in p.stdout)
    m = json.load(open(os.path.join(out, "metrics.json")))
    check("no METEOR for Bengali", m["test"]["METEOR"] is None)
    vocab = json.load(open(os.path.join(out, "vocab.json")))
    check("bengali vocabulary", "হৃদপিণ্ড" in vocab and "।" in vocab)

    gold = pd.DataFrame({"uid": [30, 31, 32], "findings_gold_bn": ["হৃদপিণ্ড বড়।", "ফুসফুস পরিষ্কার।", "x"],
                         "gold_usable": [1, 1, 0]})
    gp = os.path.join(d, "gold.csv")
    gold.to_csv(gp, index=False)
    p, out = run_train(d, "bn", ["--gold", gp, "--out", os.path.join(d, "run_gold")])
    check("gold evaluation uses usable references only",
          p.returncode == 0 and "test: 2 reports with clinician-verified" in p.stdout)


def test_learns_fake_task(extra=()):
    """The pipeline must learn: bright images -> cardiomegaly, dark -> normal."""
    d = tempfile.mkdtemp()
    make_fake_corpus(d, n=48)
    p, out = run_train(d, "en", ["--epochs", "25", "--patience", "25", "--min-epochs", "1", "--lr-enc", "3e-3",
                                 "--lr-dec", "3e-3", "--dropout", "0", "--label-smoothing", "0",
                                 "--out", os.path.join(d, "learn"), *extra])
    check("learning run finishes", p.returncode == 0)
    log = pd.read_csv(os.path.join(d, "learn", "log.csv"))
    check(f"initial loss is sane ({log.train_loss.iloc[0]:.2f} < 2*log(vocab))",
          log.train_loss.iloc[0] < 2 * np.log(20))
    check("loss goes down", log.train_loss.iloc[-1] < 0.5 * log.train_loss.iloc[0])
    pred = pd.read_csv(os.path.join(d, "learn", "test_predictions.csv"))
    right = ((pred.reference.str.contains("cardiomegaly")) ==
             (pred.generated.str.contains("cardiomegaly"))).mean()
    check(f"reports follow the image ({100 * right:.0f}% right) {' '.join(extra)}", right >= 0.8)
    return p


if __name__ == "__main__":
    test_text()
    test_generate()
    test_training()
    test_learns_fake_task()
    p = test_learns_fake_task(["--finding-head"])
    check("finding head: training positives reported", "[findings] training positives" in p.stdout)
    print("\nall stage-A tests passed")
