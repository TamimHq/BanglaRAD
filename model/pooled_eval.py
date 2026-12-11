"""
pooled_eval.py
==============
Finding head vs baseline over several seeds, as ONE paired test.

The seeds share the same test studies, so per-seed tests are not independent.
Here each bootstrap resample draws studies once and uses them for every seed;
the statistic is the head-minus-baseline difference averaged over seeds.

  python model/pooled_eval.py --dir results/stage_ab_run2/predictions \
      --gold results/gold_final/gold_test.csv --out results/stage_ab_run2/pooled.json

Expects <lang>_base_s<seed>.csv and <lang>_head_s<seed>.csv (columns uid,
reference, generated), e.g. the runs' test_predictions.csv renamed.
"""
import argparse
import glob
import json
import os
import random
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clinical_eval import FINDINGS, abnormal_f1, micro_f1  # noqa: E402
from labeler import label  # noqa: E402


def load(path, lang, uids):
    d = pd.read_csv(path, keep_default_na=False)
    d = d[d["uid"].isin(uids)].set_index("uid").loc[sorted(uids & set(d["uid"]))]
    return [label(t, lang) for t in d["reference"]], [label(t, lang) for t in d["generated"]], list(d.index)


def recall(ref, hyp):
    tp = sum(len(r & h) for r, h in zip(ref, hyp))
    fn = sum(len(r - h) for r, h in zip(ref, hyp))
    return tp / (tp + fn) if tp + fn else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a, _ = ap.parse_known_args()
    g = pd.read_csv(a.gold)
    uids = set(g.loc[g.get("gold_usable", 1) == 1, "uid"])
    metrics = {"micro_f1": micro_f1, "recall": recall, "abnormal_f1": abnormal_f1}
    out = {}
    for lang in ("en", "bn"):
        seeds = sorted({re.search(r"_s(\d+)\.csv$", p).group(1)
                        for p in glob.glob(os.path.join(a.dir, f"{lang}_base_s*.csv"))})
        pairs = []
        for s in seeds:
            hp = os.path.join(a.dir, f"{lang}_head_s{s}.csv")
            if not os.path.isfile(hp):
                continue
            ref, base, u1 = load(os.path.join(a.dir, f"{lang}_base_s{s}.csv"), lang, uids)
            ref2, head, u2 = load(hp, lang, uids)
            assert u1 == u2 and ref == ref2, f"{lang} seed {s}: studies or references differ"
            pairs.append((ref, base, head))
        if not pairs:
            continue
        k = len(pairs[0][0])
        rng = random.Random(a.seed)
        res = {"seeds": seeds[:len(pairs)], "studies": k}
        boots = {m: [] for m in metrics}
        for _ in range(a.n):
            idx = [rng.randrange(k) for _ in range(k)]
            for m, fn in metrics.items():
                diffs = [fn([r[i] for i in idx], [h[i] for i in idx]) - fn([r[i] for i in idx], [b[i] for i in idx])
                         for r, b, h in pairs]
                boots[m].append(sum(diffs) / len(diffs))
        for m, fn in metrics.items():
            base_v = [fn(r, b) for r, b, h in pairs]
            head_v = [fn(r, h) for r, b, h in pairs]
            d = sorted(boots[m])
            res[m] = {"baseline_mean": sum(base_v) / len(base_v), "head_mean": sum(head_v) / len(head_v),
                      "diff": sum(head_v) / len(head_v) - sum(base_v) / len(base_v),
                      "ci": (d[int(0.025 * a.n)], d[int(0.975 * a.n) - 1]),
                      "p_not_better": sum(x <= 0 for x in d) / a.n}
        # per finding, pooled over seeds: recall of base vs head
        per = []
        for f in FINDINGS:
            sup = sum(f in r for r in pairs[0][0])
            if not sup:
                continue
            rb = sum(sum(f in rr and f in bb for rr, bb in zip(r, b)) for r, b, h in pairs) / (sup * len(pairs))
            rh = sum(sum(f in rr and f in hh for rr, hh in zip(r, h)) for r, b, h in pairs) / (sup * len(pairs))
            per.append({"finding": f, "support": sup, "recall_base": rb, "recall_head": rh})
        res["per_finding_recall"] = per
        out[lang] = res
        name = {"en": "English", "bn": "Bengali"}[lang]
        print(f"\n{name}: {len(pairs)} seeds x {k} gold studies, {a.n} paired resamples")
        for m in metrics:
            v = res[m]
            print(f"  {m:12s} baseline {v['baseline_mean']:.3f} -> head {v['head_mean']:.3f} | "
                  f"diff {v['diff']:+.3f}  95% CI {v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}  "
                  f"P(head not better) {v['p_not_better']:.4f}")
        print("  recall by finding (mean over seeds): " + ", ".join(
            f"{x['finding']} {x['recall_base']:.2f}->{x['recall_head']:.2f} (n={x['support']})" for x in per))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"\n[saved] {a.out}")


if __name__ == "__main__":
    main()
