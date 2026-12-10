"""
summarize_runs.py
=================
Tables for the runs made by scripts/run_stage_ab.sh:
  1. every run
  2. mean ± sd over seeds for each setting (en_base, en_head, bn_base, bn_head)
  3. paired head-vs-baseline comparisons on the 98 gold studies, per seed

  python model/summarize_runs.py /kaggle/working/runs      (writes summary.csv)
"""
import json
import os
import re
import sys

import pandas as pd


def main(root):
    rows = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        mpath = os.path.join(d, "metrics.json")
        if not os.path.isfile(mpath):
            continue
        m = json.load(open(mpath))
        t = m.get("test", {})
        cpath = os.path.join(d, "clinical_gold98.json")
        c = json.load(open(cpath))["pred"]["summary"] if os.path.isfile(cpath) else {}
        mm = re.match(r"(.+?)(?:_s(\d+))?$", name)
        rows.append({
            "run": name, "setting": mm.group(1), "seed": mm.group(2),
            "best_epoch": m.get("best_epoch"),
            "BLEU-1": t.get("BLEU-1"), "BLEU-4": t.get("BLEU-4"), "METEOR": t.get("METEOR"),
            "ROUGE-L": t.get("ROUGE-L"), "CIDEr": t.get("CIDEr"),
            "different_reports": t.get("unique_reports"),
            "clin_P": c.get("micro_precision"), "clin_R": c.get("micro_recall"),
            "clin_F1": c.get("micro_f1"), "macro_F1": c.get("macro_f1"),
            "abnormal_F1": c.get("abnormal_f1"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        print(f"no runs with metrics.json under {root}")
        return
    df.to_csv(os.path.join(root, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    print("\nALL RUNS (BLEU etc. on each run's test set: en 640, bn 98 gold; clinical on the 98 gold)")
    print(df.drop(columns=["setting", "seed"]).to_string(index=False, float_format=f3))

    cols = ["BLEU-4", "CIDEr", "clin_P", "clin_R", "clin_F1", "abnormal_F1", "different_reports"]
    g = df.groupby("setting")[cols]
    agg = g.mean().round(3).astype(str) + " ± " + g.std().fillna(0).round(3).astype(str)
    agg.insert(0, "seeds", df.groupby("setting").size())
    print("\nMEAN ± SD OVER SEEDS")
    print(agg.to_string())

    pr = []
    for f in sorted(os.listdir(root)):
        mm = re.match(r"paired_(en|bn)_s(\d+)\.json$", f)
        if mm:
            p = json.load(open(os.path.join(root, f)))["paired"]
            pr.append({"lang": mm.group(1), "seed": mm.group(2),
                       "clin_F1_diff": p["micro_f1"]["diff"],
                       "CI": f"{p['micro_f1']['ci'][0]:+.3f} to {p['micro_f1']['ci'][1]:+.3f}",
                       "P(head not better)": p["micro_f1"]["p_not_better"],
                       "abnormal_F1_diff": p["abnormal_f1"]["diff"],
                       "P(abn not better)": p["abnormal_f1"]["p_not_better"]})
    if pr:
        print("\nFINDING HEAD minus BASELINE (same seed, same 98 gold studies, paired bootstrap)")
        print(pd.DataFrame(pr).to_string(index=False, float_format=lambda x: f"{x:+.3f}"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working/runs")
