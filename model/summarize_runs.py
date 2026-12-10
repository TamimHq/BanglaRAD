"""
summarize_runs.py
=================
One table for the runs made by scripts/run_stage_ab.sh.

  python model/summarize_runs.py /kaggle/working/runs
Writes summary.csv next to the runs.
"""
import json
import os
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
        rows.append({
            "run": name, "best_epoch": m.get("best_epoch"),
            "test_n": "98 gold" if name.startswith("bn") else 640,
            "BLEU-1": t.get("BLEU-1"), "BLEU-4": t.get("BLEU-4"), "METEOR": t.get("METEOR"),
            "ROUGE-L": t.get("ROUGE-L"), "CIDEr": t.get("CIDEr"),
            "different_reports": t.get("unique_reports"),
            "gold98_clinical_P": c.get("micro_precision"), "gold98_clinical_R": c.get("micro_recall"),
            "gold98_clinical_F1": c.get("micro_f1"), "gold98_macro_F1": c.get("macro_f1"),
            "gold98_abnormal_F1": c.get("abnormal_f1"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        print(f"no runs with metrics.json under {root}")
        return
    df.to_csv(os.path.join(root, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print("\nSUMMARY (word overlap on each run's test set; clinical scores on the 98 gold studies)")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working/runs")
