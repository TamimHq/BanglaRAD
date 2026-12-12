"""
c1.py
=====
Stage C1: Bengali reports by translation. The English model writes the report,
and the same self-checking pipeline that built the training corpus
(data/translate_reports.py) translates it. C1 is compared with C2, the model
trained to write Bengali directly, on the 98 physician-corrected gold studies.

  # 1. English test predictions -> a manifest for the translation pipeline
  python model/c1.py prepare --pred-dir results/stage_ab_run2/predictions \
      --gold results/gold_final/gold_test.csv --out c1/manifest_c1.csv
  # 2. translate (GPU); tm_c1.csv = the translation memory with commas removed
  #    from its English keys, because the model's English has no commas
  python data/translate_reports.py --manifest c1/manifest_c1.csv --tm c1/tm_c1.csv \
      --out c1/c1_bn.csv --log c1/c1_attempts.csv
  # 3. score C1 against C2 (same references, same scorer)
  python model/c1.py evaluate --translations c1/c1_bn.csv \
      --pred-dir results/stage_ab_run2/predictions --gold results/gold_final/gold_test.csv \
      --out results/c1

Rows of the manifest are keyed "<source file>|<uid>", e.g. "en_head_s42|2".
"""
import argparse
import glob
import json
import os
import random
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from clinical_eval import abnormal_f1, micro_f1  # noqa: E402
from labeler import label  # noqa: E402
from text import clean_report  # noqa: E402


def readable_en(tokens):
    """'the heart is normal . no effusion .' -> 'The heart is normal. No effusion.'"""
    sents = [s.strip() for s in str(tokens).split(" .") if s.strip(" .")]
    return " ".join(s[:1].upper() + s[1:] + "." for s in sents)


def gold_uids(gold):
    g = pd.read_csv(gold)
    return set(g.loc[g.get("gold_usable", 1) == 1, "uid"])


def prepare(a):
    uids = gold_uids(a.gold)
    rows = []
    for p in sorted(glob.glob(os.path.join(a.pred_dir, "en_*_s*.csv"))):
        name = os.path.splitext(os.path.basename(p))[0]
        d = pd.read_csv(p, keep_default_na=False)
        d = d[d["uid"].isin(uids)]
        rows += [{"uid": f"{name}|{u}", "findings": readable_en(t), "impression": ""}
                 for u, t in zip(d["uid"], d["generated"])]
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    # the generated English has no commas (training text was cleaned), so the
    # translation memory's verified sentences match only without theirs
    tm = pd.read_csv(a.tm)
    tm["en_sentence"] = tm["en_sentence"].astype(str).str.replace(",", "", regex=False)
    tm = tm.drop_duplicates("en_sentence")
    tm.to_csv(os.path.join(out_dir, "tm_c1.csv"), index=False)
    print(f"translation memory without commas: {len(tm)} sentences -> {out_dir}/tm_c1.csv")
    n_unique = len({r["findings"] for r in rows})
    print(f"{len(rows)} reports ({n_unique} different) from "
          f"{len({r['uid'].split('|')[0] for r in rows})} prediction files -> {a.out}")


# ---------------------------------------------------------------- evaluation

def precision(ref, hyp):
    tp = sum(len(r & h) for r, h in zip(ref, hyp))
    fp = sum(len(h - r) for r, h in zip(ref, hyp))
    return tp / (tp + fp) if tp + fp else 0.0


def recall(ref, hyp):
    tp = sum(len(r & h) for r, h in zip(ref, hyp))
    fn = sum(len(r - h) for r, h in zip(ref, hyp))
    return tp / (tp + fn) if tp + fn else 0.0


METRICS = {"micro_f1": micro_f1, "recall": recall, "abnormal_f1": abnormal_f1}


def pooled(pairs, n=5000, seed=0):
    """pairs: [(ref_sets, hyp_a, hyp_b)] per seed, same studies in the same order.
    Bootstrap over studies, shared by all seeds; statistic = mean over seeds of B - A."""
    k = len(pairs[0][0])
    rng = random.Random(seed)
    boots = {m: [] for m in METRICS}
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        for m, fn in METRICS.items():
            d = [fn([r[i] for i in idx], [b[i] for i in idx]) - fn([r[i] for i in idx], [x[i] for i in idx])
                 for r, x, b in pairs]
            boots[m].append(sum(d) / len(d))
    out = {}
    for m, fn in METRICS.items():
        a_v = [fn(r, x) for r, x, b in pairs]
        b_v = [fn(r, b) for r, x, b in pairs]
        diff = sum(bv - av for av, bv in zip(a_v, b_v)) / len(pairs)
        bs = sorted(boots[m])
        p_nb = sum(x <= 0 for x in bs) / n          # P(B not better), as pooled_eval.py
        p2 = 2 * min(sum(x <= 0 for x in bs), sum(x >= 0 for x in bs)) / n
        out[m] = {"A": round(sum(a_v) / len(a_v), 4), "B": round(sum(b_v) / len(b_v), 4),
                  "diff": round(diff, 4), "ci95": [round(bs[int(0.025 * n)], 4), round(bs[int(0.975 * n)], 4)],
                  "p_not_better": round(p_nb, 4), "p_two_sided": round(min(1.0, p2), 4), "resamples": n}
    return out


def evaluate(a):
    from metrics import nlg_scores
    uids = sorted(gold_uids(a.gold))
    tr = pd.read_csv(a.translations, keep_default_na=False)
    tr["source"] = tr["uid"].str.split("|").str[0]
    tr["study"] = tr["uid"].str.split("|").str[1].astype(int)
    os.makedirs(os.path.join(a.out, "predictions"), exist_ok=True)

    systems = {}                                     # name -> {seed: DataFrame(uid, reference, generated)}
    for p in sorted(glob.glob(os.path.join(a.pred_dir, "bn_*_s*.csv"))):
        name = os.path.splitext(os.path.basename(p))[0]
        kind, seed = re.match(r"bn_(\w+)_s(\d+)", name).groups()
        d = pd.read_csv(p, keep_default_na=False).set_index("uid").loc[uids].reset_index()
        systems.setdefault(f"C2 {kind}", {})[seed] = d
        src = f"en_{kind}_s{seed}"
        t = tr[tr["source"] == src].set_index("study")
        if len(t):
            c1 = d[["uid", "reference"]].copy()
            c1["generated"] = [clean_report(t.loc[u, "findings_bn"], "bn") for u in d["uid"]]
            c1.to_csv(os.path.join(a.out, "predictions", f"bn_c1_{kind}_s{seed}.csv"), index=False)
            systems.setdefault(f"C1 {kind}", {})[seed] = c1

    rows = []
    for sysname, by_seed in systems.items():
        for seed, d in sorted(by_seed.items()):
            ref = [label(x, "bn") for x in d["reference"]]
            hyp = [label(x, "bn") for x in d["generated"]]
            s = nlg_scores(d["reference"].tolist(), d["generated"].tolist(), "bn")
            rows.append({"system": sysname, "seed": seed, "BLEU-4": s["BLEU-4"], "CIDEr": s["CIDEr"],
                         "micro_f1": micro_f1(ref, hyp), "precision": precision(ref, hyp),
                         "recall": recall(ref, hyp),
                         "abnormal_f1": abnormal_f1(ref, hyp),
                         "unique_reports": d["generated"].nunique()})
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(a.out, "per_run.csv"), index=False)
    mean = per.drop(columns=["seed"]).groupby("system").agg(["mean", "std"])

    tests = {}
    for a_name, b_name in [("C2 head", "C1 head"), ("C2 base", "C1 base"), ("C1 base", "C1 head")]:
        if a_name not in systems or b_name not in systems:
            continue
        seeds = sorted(set(systems[a_name]) & set(systems[b_name]))
        pairs = []
        for s in seeds:
            da, db = systems[a_name][s], systems[b_name][s]
            assert list(da["uid"]) == list(db["uid"])
            pairs.append(([label(x, "bn") for x in da["reference"]],
                          [label(x, "bn") for x in da["generated"]],
                          [label(x, "bn") for x in db["generated"]]))
        tests[f"{b_name} minus {a_name}"] = {"seeds": seeds, "studies": len(uids), **pooled(pairs, a.n)}

    status = tr.groupby("source")["bn_status"].apply(lambda s: round((s == "accepted").mean(), 3)).to_dict() \
        if "bn_status" in tr else {}
    res = {"studies": len(uids), "translation_accepted": status, "pooled_tests": tests,
           "mean_sd": {s: {m: [round(mean.loc[s, (m, "mean")], 4), round(mean.loc[s, (m, "std")], 4)]
                           for m in ("BLEU-4", "CIDEr", "micro_f1", "precision", "recall", "abnormal_f1")}
                       for s in mean.index}}
    with open(os.path.join(a.out, "c1_results.json"), "w") as f:
        json.dump(res, f, indent=1)

    pd.set_option("display.width", 160)
    print(f"\nBengali, {len(uids)} physician-corrected studies, mean (SD) over seeds\n")
    print(f"{'system':10s} {'BLEU-4':>14s} {'CIDEr':>14s} {'clinical F1':>14s} {'recall':>14s} {'abnormal F1':>14s}")
    for s in ["C2 base", "C2 head", "C1 base", "C1 head"]:
        if s in res["mean_sd"]:
            v = res["mean_sd"][s]
            print(f"{s:10s} " + " ".join(f"{v[m][0]:7.3f} ({v[m][1]:.3f})"
                                         for m in ("BLEU-4", "CIDEr", "micro_f1", "recall", "abnormal_f1")))
    print(f"\nPooled paired bootstrap over seeds (B minus A, {a.n} resamples; P = P(B not better))")
    for name, t in tests.items():
        print(f"  {name}:")
        for m in METRICS:
            r = t[m]
            print(f"    {m:12s} {r['A']:.3f} -> {r['B']:.3f}  diff {r['diff']:+.3f} "
                  f"(95% CI {r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f}), "
                  f"P {'< ' + format(1 / a.n, '.4f') if r['p_not_better'] == 0 else '= ' + format(r['p_not_better'], '.3f')}")
    if status:
        print(f"\nTranslations that passed every check: {status}")
    print(f"\nwritten: {a.out}/c1_results.json, per_run.csv, predictions/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--pred-dir", required=True)
    p.add_argument("--gold", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tm", default=os.path.join(HERE, "..", "data", "lexicon", "translation_memory.csv"))
    e = sub.add_parser("evaluate")
    e.add_argument("--translations", required=True, help="translate_reports.py output (uid, findings_bn, bn_status)")
    e.add_argument("--pred-dir", required=True)
    e.add_argument("--gold", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    {"prepare": prepare, "evaluate": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
