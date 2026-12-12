"""
Offline test for model/c1.py (Stage C1, translate the English model's reports).

1. prepare: English predictions -> manifest; the translation pipeline runs on it
   (NLLB replaced by a stand-in, so no download).
2. evaluate: if the "translations" are C2's own reports, C1 minus C2 must be exactly 0.

Run:  python tests/test_c1.py
"""
import json
import os
import subprocess
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "data"))
PRED = os.path.join(ROOT, "results", "stage_ab_run2", "predictions")
GOLD = os.path.join(ROOT, "results", "gold_final", "gold_test.csv")
fails = 0


def check(name, ok):
    global fails
    print(f"{'PASS' if ok else 'FAIL'} {name}")
    fails += not ok


def main():
    import c1
    check("readable English", c1.readable_en("the heart is normal . no effusion .")
          == "The heart is normal. No effusion.")
    d = tempfile.mkdtemp()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "model", "c1.py"), "prepare", "--pred-dir", PRED,
                        "--gold", GOLD, "--out", f"{d}/manifest_c1.csv"], capture_output=True, text=True)
    m = pd.read_csv(f"{d}/manifest_c1.csv")
    check("manifest: 6 files x 98 gold studies", r.returncode == 0 and len(m) == 588)
    check("comma-free translation memory written",
          not pd.read_csv(f"{d}/tm_c1.csv").en_sentence.str.contains(",").any())

    # the real pipeline on the manifest, with NLLB replaced by a stand-in
    import translate_reports as trp
    trp.build_translator = lambda *a, **k: (lambda texts, kw: ["ফুসফুস পরিষ্কার।" if t else "" for t in texts],
                                             lambda texts: ["The lungs are clear." for _ in texts])
    sys.argv = ["translate_reports.py", "--manifest", f"{d}/manifest_c1.csv", "--tm", f"{d}/tm_c1.csv",
                "--out", f"{d}/c1_bn.csv", "--log", f"{d}/log.csv", "--device", "cpu", "--show-review", "0"]
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        trp.main()
    out = pd.read_csv(f"{d}/c1_bn.csv", keep_default_na=False)
    check("pipeline ran on the manifest", len(out) == 588 and {"findings_bn", "bn_status"} <= set(out.columns))
    tm_used = out["bn_tm_sentences"].sum() / out["bn_sentences"].sum()
    print(f"     sentences from the translation memory: {tm_used:.0%}")
    check("translation memory used for most sentences", tm_used > 0.6)

    # evaluate: C2's reports as the "translations" -> C1 == C2
    rows = []
    for kind in ("base", "head"):
        for s in ("42", "43", "44"):
            c2 = pd.read_csv(f"{PRED}/bn_{kind}_s{s}.csv", keep_default_na=False)
            rows += [{"uid": f"en_{kind}_s{s}|{u}", "findings_bn": g, "bn_status": "accepted"}
                     for u, g in zip(c2.uid, c2.generated)]
    pd.DataFrame(rows).to_csv(f"{d}/fake.csv", index=False)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "model", "c1.py"), "evaluate", "--translations",
                        f"{d}/fake.csv", "--pred-dir", PRED, "--gold", GOLD, "--out", f"{d}/res", "--n", "300"],
                       capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
    res = json.load(open(f"{d}/res/c1_results.json"))
    t = res["pooled_tests"]["C1 head minus C2 head"]
    check("identical reports -> difference 0", all(t[m]["diff"] == 0 for m in ("micro_f1", "recall", "abnormal_f1")))
    check("C2 head clinical F1 matches the published 0.115",
          abs(res["mean_sd"]["C2 head"]["micro_f1"][0] - 0.115) < 0.0015)
    print("\nall C1 tests passed" if not fails else f"\n{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
