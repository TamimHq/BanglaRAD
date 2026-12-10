"""
train.py
========
Train and evaluate the image -> report model (Stage A: English; Stage B:
Bengali with --lang bn).

Kaggle (GPU on), after prepare_iu_xray.py:
  !pip install -q pycocoevalcap
  !python BanglaRAD/model/train.py --lang en

Outputs in --out (default /kaggle/working/runs/stage_a_<lang>):
  best.pt                 best checkpoint (by validation CIDEr, see --select)
  vocab.json, args.json
  log.csv                 per-epoch loss and validation scores
  metrics.json            final validation and test scores (beam search)
  test_predictions.csv    uid, reference, generated
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter
from functools import partial

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from clinical_eval import compare  # noqa: E402
from dataset import FINDING_NAMES, ReportDataset, collate, load_images, read_manifest  # noqa: E402
from labeler import label  # noqa: E402
from metrics import format_scores, nlg_scores  # noqa: E402
from network import ReportGenerator  # noqa: E402
from text import Vocab, clean_report  # noqa: E402

# words that, in IU X-ray, nearly always report a positive finding (not "no effusion"):
# a rough check that the model says more than the all-normal report
FINDING_WORDS = ["cardiomegaly", "granuloma", "atelectasis", "nodule", "degenerative",
                 "emphysema", "scoliosis", "calcified"]
KAGGLE = os.path.isdir("/kaggle/working")
DEFAULT_DIR = "/kaggle/working/iu_xray_processed" if KAGGLE else "./iu_xray_processed"


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=["en", "bn"], default="en")
    ap.add_argument("--manifest", default=None,
                    help="default: manifest.csv (en) or manifest_bn.csv (bn) in the prep folder")
    ap.add_argument("--text-col", default=None, help="default: findings / findings_bn")
    ap.add_argument("--image-root", default=None, help="images folder, if paths moved")
    ap.add_argument("--gold", default=None,
                    help="bn only: gold_test.csv; test scores are then computed on the "
                         "clinician-verified references (gold_usable == 1)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep-xxxx", type=int, default=1,
                    help="keep the de-identification token 'xxxx' in English text (R2Gen does)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10,
                    help="stop after this many epochs without a better validation score")
    ap.add_argument("--select", default="combined", choices=["combined", "CIDEr", "clinical", "BLEU-4"],
                    help="validation score that picks the best epoch. combined = CIDEr + clinical F1. "
                         "BLEU-4 rewards the all-normal report (Stage A run 1 kept epoch 1); CIDEr "
                         "alone ignores whether findings are right (finding-head run kept epoch 5)")
    ap.add_argument("--smooth", type=int, default=3,
                    help="judge an epoch by the mean of its validation score and the previous "
                         "smooth-1 epochs, so one noisy spike can't win (Bengali run 1 kept "
                         "epoch 6 that way)")
    ap.add_argument("--min-epochs", type=int, default=10,
                    help="earlier epochs can't be chosen as best (they write near-identical reports)")
    ap.add_argument("--image-cache", default=None,
                    help="resized-image cache (.npz); default: next to the manifest. Reused if the "
                         "studies match, so images are decoded once per session")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr-enc", type=float, default=5e-5)
    ap.add_argument("--lr-dec", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=60, help="words per report (longer ones are cut)")
    ap.add_argument("--min-freq", type=int, default=3, help="vocabulary: words seen this often in training")
    ap.add_argument("--finding-head", action="store_true",
                    help="add the finding classifier: predicts the 14 labeler findings from the "
                         "image and feeds them to the decoder as extra tokens")
    ap.add_argument("--finding-weight", type=float, default=1.0,
                    help="weight of the finding loss next to the report loss")
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--no-repeat-ngram", type=int, default=3)
    ap.add_argument("--backbone", default="densenet121", choices=["densenet121", "tiny"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="use only N studies per split (smoke tests)")
    ap.add_argument("--device", default=None)
    a, _ = ap.parse_known_args()
    a.manifest = a.manifest or os.path.join(
        DEFAULT_DIR, "manifest.csv" if a.lang == "en" else "manifest_bn.csv")
    a.out = a.out or (f"/kaggle/working/runs/stage_a_{a.lang}" if KAGGLE else f"./runs/stage_a_{a.lang}")
    return a


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def run_generation(model, loader, vocab, device, beam, no_repeat, max_len):
    model.eval()
    uids, refs, hyps = [], [], []
    for imgs, _, _, u, texts in loader:
        out = model.generate(imgs.to(device), vocab.bos, vocab.eos, max_len=max_len,
                             beam=beam, no_repeat_ngram=no_repeat)
        uids += u
        refs += texts
        hyps += [vocab.decode(o) for o in out]
    return uids, refs, hyps


def cached_images(parts, a):
    """Decode + resize all studies once; reuse the .npz in later runs of the session."""
    cache = a.image_cache or os.path.join(os.path.dirname(os.path.abspath(a.manifest)),
                                          "images_256.npz")
    want = pd.concat(parts.values())["uid"].tolist()
    arr, uids = None, []
    if os.path.isfile(cache):
        z = np.load(cache)
        uids, arr = z["uids"].tolist(), z["images"]
        if not set(want) <= set(uids):
            arr = None
        else:
            print(f"[images] using cache {cache}")
    if arr is None:
        allp = pd.concat(parts.values())
        arr = load_images(allp, a.image_root, workers=4 if a.workers else 1)
        uids = allp["uid"].tolist()
        try:
            np.savez(cache, uids=np.array(uids), images=arr)
        except OSError as e:
            print(f"[images] cache not saved: {e}")
    pos = {u: i for i, u in enumerate(uids)}
    return {s: arr[[pos[u] for u in p["uid"]]] for s, p in parts.items()}


def diversity(hyps):
    c = Counter(hyps)
    top, n = c.most_common(1)[0] if c else ("", 0)
    return {"unique_reports": len(c), "share_most_common": n / max(1, len(hyps)),
            "most_common": top}


def main():
    a = parse()
    seed_all(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"
    print(f"[setup] {a.lang} | device {device} | out {a.out}")

    df = read_manifest(a.manifest, a.lang, a.text_col, keep_xxxx=bool(a.keep_xxxx))
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    if a.lang == "bn":       # silver: train/validate only on reports the checker accepted
        for s in ("train", "val"):
            n0 = len(parts[s])
            parts[s] = parts[s][parts[s]["bn_ok"]]
            print(f"[data] {s}: {len(parts[s])}/{n0} accepted Bengali reports")
    gold = None
    if a.gold:
        gold = pd.read_csv(a.gold)
        gold = gold[gold.get("gold_usable", 1) == 1]
        gmap = dict(zip(gold["uid"], gold["findings_gold_bn"]))
        t = parts["test"]
        t = t[t["uid"].isin(gmap)].copy()
        t["text"] = t["uid"].map(lambda u: clean_report(gmap[u], a.lang))
        parts["test"] = t[t["text"].str.len() > 0]
        print(f"[data] test: {len(parts['test'])} reports with clinician-verified references")
    if a.limit:
        parts = {s: p.head(a.limit) for s, p in parts.items()}

    vocab = Vocab.build(parts["train"]["text"], a.min_freq)
    vocab.save(os.path.join(a.out, "vocab.json"))
    lens = parts["train"]["text"].str.split().str.len()
    print(f"[data] train/val/test = {len(parts['train'])}/{len(parts['val'])}/{len(parts['test'])} | "
          f"vocab {len(vocab)} (min freq {a.min_freq}) | words per report: median "
          f"{int(lens.median())}, {100 * (lens > a.max_len).mean():.1f}% longer than {a.max_len}")
    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    t0 = time.time()
    imgs = cached_images(parts, a)
    print(f"[images] {sum(len(x) for x in imgs.values())} studies ready in {time.time() - t0:.0f}s")

    col = partial(collate, pad=vocab.pad)
    mk = lambda s, train, bs: DataLoader(  # noqa: E731
        ReportDataset(parts[s], imgs[s], vocab, a.max_len, train, a.lang), batch_size=bs, shuffle=train,
        num_workers=a.workers, collate_fn=col, pin_memory=amp, drop_last=train and len(parts[s]) > bs,
        persistent_workers=a.workers > 0)
    train_dl = mk("train", True, a.batch_size)
    val_dl, test_dl = mk("val", False, 32), mk("test", False, 32)

    model = ReportGenerator(len(vocab), vocab.pad, a.d_model, a.layers, a.heads, 4 * a.d_model,
                            a.dropout, a.max_len, a.backbone, not a.no_pretrained,
                            n_findings=len(FINDING_NAMES) if a.finding_head else 0).to(device)
    if a.finding_head:
        y = train_dl.dataset.labels
        pos = y.sum(0)
        print("[findings] training positives: " + ", ".join(
            f"{n} {int(c)}" for n, c in zip(FINDING_NAMES, pos.tolist())))
        # rare findings weigh more (capped), so the head doesn't just predict "absent"
        pos_weight = ((len(y) - pos) / pos.clamp(min=1)).clamp(max=10).to(device)
    enc = list(model.encoder.cnn.parameters())
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr_enc}, {"params": rest, "lr": a.lr_dec}],
                            weight_decay=a.weight_decay)
    steps = a.epochs * max(1, len(train_dl))
    warm = max(1, len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] {a.backbone} + {a.layers}-layer Transformer decoder, {n_par:.1f}M parameters")

    log_path = os.path.join(a.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_BLEU-4", "val_CIDEr", "val_ROUGE-L",
                                "val_clinical_f1", "unique_val_reports", "seconds"])
    best, best_ep, bad, history = -1.0, 0, 0, []
    a.min_epochs = min(a.min_epochs, a.epochs)
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for imgs_b, ids, y, _, _ in train_dl:
            imgs_b, ids = imgs_b.to(device, non_blocking=True), ids.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits, find_logits = model(imgs_b, ids)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                       ids[:, 1:].reshape(-1), ignore_index=vocab.pad,
                                       label_smoothing=a.label_smoothing)
                if find_logits is not None:
                    loss = loss + a.finding_weight * F.binary_cross_entropy_with_logits(
                        find_logits.float(), y.to(device), pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * ids.size(0)
            n += ids.size(0)
        # quick validation: greedy decoding
        _, refs, hyps = run_generation(model, val_dl, vocab, device, 1, a.no_repeat_ngram, a.max_len)
        s = nlg_scores(refs, hyps, lang="xx")             # no METEOR during training
        _, vce = compare([label(r, a.lang) for r in refs], [label(h, a.lang) for h in hyps])
        div = diversity(hyps)
        secs = time.time() - t0
        mark = ""
        s["clinical"] = vce["micro_f1"]
        s["combined"] = s["CIDEr"] + vce["micro_f1"]
        history.append(s[a.select])
        score = float(np.mean(history[-a.smooth:]))
        if ep >= a.min_epochs and score > best:
            best, best_ep, bad, mark = score, ep, 0, "  * best"
            torch.save({"model": model.state_dict(), "epoch": ep, "args": vars(a)},
                       os.path.join(a.out, "best.pt"))
        elif ep >= a.min_epochs:
            bad += 1
        print(f"[epoch {ep:2d}] loss {tot / max(1, n):.3f} | val BLEU-4 {s['BLEU-4']:.3f} "
              f"CIDEr {s['CIDEr']:.3f} ROUGE-L {s['ROUGE-L']:.3f} | {div['unique_reports']} "
              f"different reports, top one {100 * div['share_most_common']:.0f}% | "
              f"clinical F1 {vce['micro_f1']:.3f} | {a.select} avg {score:.3f} | {secs:.0f}s{mark}",
              flush=True)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, round(tot / max(1, n), 4), round(s["BLEU-4"], 4),
                                    round(s["CIDEr"], 4), round(s["ROUGE-L"], 4),
                                    round(vce["micro_f1"], 4),
                                    div["unique_reports"], round(secs)])
        if bad >= a.patience:
            print(f"[stop] no better val {a.select} for {a.patience} epochs")
            break

    # final evaluation with the best checkpoint and beam search
    ck = torch.load(os.path.join(a.out, "best.pt"), map_location=device)
    model.load_state_dict(ck["model"])
    results = {"best_epoch": best_ep}
    for name, dl in (("val", val_dl), ("test", test_dl)):
        uids, refs, hyps = run_generation(model, dl, vocab, device, a.beam, a.no_repeat_ngram,
                                          a.max_len)
        sc = nlg_scores(refs, hyps, lang=a.lang)
        sc.update({k: v for k, v in diversity(hyps).items() if k != "most_common"})
        results[name] = sc
        print(f"[{name}] beam {a.beam}: {format_scores({k: sc[k] for k in sc if k.isupper() or '-' in k})}")
        if name == "test":
            pd.DataFrame({"uid": uids, "reference": refs, "generated": hyps}).to_csv(
                os.path.join(a.out, "test_predictions.csv"), index=False)
            div = diversity(hyps)
            if a.lang == "en":
                cov = " ".join(f"{w} {sum(w in h for h in hyps)}/{sum(w in r for r in refs)}"
                               for w in FINDING_WORDS)
                print(f"[test] findings mentioned (generated/reference): {cov}")
            print(f"[test] {div['unique_reports']} different reports for {len(hyps)} studies; "
                  f"most common ({100 * div['share_most_common']:.0f}%): {div['most_common'][:150]}")
            per, ce = compare([label(r, a.lang) for r in refs], [label(h, a.lang) for h in hyps])
            results["test_clinical"] = ce
            results["test_clinical_per_finding"] = per.to_dict("records")
            print(f"[test] clinical: micro P/R/F1 {ce['micro_precision']:.3f}/"
                  f"{ce['micro_recall']:.3f}/{ce['micro_f1']:.3f} | macro F1 {ce['macro_f1']:.3f} | "
                  f"abnormal-vs-normal F1 {ce['abnormal_f1']:.3f}")
            for r in per[per.support > 0].sort_values("support", ascending=False).head(6).itertuples():
                print(f"         {r.finding:20s} support {r.support:3d}  P {r.precision:.2f}  "
                      f"R {r.recall:.2f}  F1 {r.f1:.2f}")
            for u, r, h in list(zip(uids, refs, hyps))[:4]:
                print(f"\n  uid {u}\n  REF: {r}\n  GEN: {h}")
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"\n[saved] {a.out}/metrics.json, test_predictions.csv, best.pt (epoch {best_ep})")


if __name__ == "__main__":
    main()
