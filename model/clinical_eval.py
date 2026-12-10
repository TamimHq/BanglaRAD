"""
clinical_eval.py
================
Clinical-efficacy scores: does the generated report state the same findings
as the reference report? Per finding (14, see labeler.py): precision,
recall, F1 of "present"; plus micro/macro averages and normal-vs-abnormal.

  # score a model's predictions (CSV with reference, generated)
  python model/clinical_eval.py --pred runs/stage_a_en/test_predictions.csv --lang en

  # check the labeler itself
  python model/clinical_eval.py --check-mesh  iu_xray_processed/manifest.csv
        English labeler vs IU X-ray's MeSH tags (assigned by human indexers)
  python model/clinical_eval.py --check-parallel manifest_bn.csv
        Bengali labeler on the Bengali reports vs English labeler on the same
        reports in English (agreement = the Bengali labeler and the translation
        keep the findings)
"""
import argparse
import json
import os
import random
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labeler import FINDINGS, SENT, label  # noqa: E402

MESH = {
    "cardiomegaly": ["cardiomegaly"],
    "pleural_effusion": ["pleural effusion"],
    "pneumothorax": ["pneumothorax"],
    "airspace_disease": ["consolidation", "pneumonia", "infiltrate", "airspace disease"],
    "lung_opacity": ["opacity"],
    "atelectasis": ["atelectasis"],
    "nodule_mass": ["nodule", "mass"],
    "granuloma": ["granulom"],
    "edema": ["edema"],
    "emphysema": ["emphysema", "hyperdistention", "pulmonary disease, chronic obstructive"],
    "degenerative_spine": ["degenerative", "osteophyte", "spondylosis"],
    "scoliosis": ["scoliosis"],
    "fracture": ["fracture"],
    "calcification": ["calcinosis", "calcified"],
}


def sentences_with(text, finding, lang):
    """Sentences of a report that mention the finding (present or negated)."""
    return [x.strip() for x in SENT.split(str(text)) if finding in mentioned_any(x, lang)]


def mentioned_any(text, lang):
    from labeler import mentioned
    return mentioned(text, lang)


def show_disagreements(uids, a_texts, a_sets, a_lang, b_texts, b_sets, b_lang, findings, n,
                       a_name, b_name):
    """Print up to n studies per finding where the two label sets disagree."""
    for f in findings:
        rows = [i for i in range(len(uids)) if (f in a_sets[i]) != (f in b_sets[i])]
        print(f"\n--- {f}: {len(rows)} disagreements (showing {min(n, len(rows))}) ---")
        for i in rows[:n]:
            say = lambda s: "present" if f in s else "absent"  # noqa: E731
            print(f"  uid {uids[i]}: {a_name} {say(a_sets[i])}, {b_name} {say(b_sets[i])}")
            for t in sentences_with(a_texts[i], f, a_lang)[:3]:
                print(f"     {a_name}: {t}")
            if b_texts is not None:
                for t in sentences_with(b_texts[i], f, b_lang)[:3]:
                    print(f"     {b_name}: {t}")


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def compare(ref_sets, hyp_sets):
    """Per-finding counts and scores; ref = truth, hyp = prediction."""
    rows, TP, FP, FN = [], 0, 0, 0
    for f in FINDINGS:
        tp = sum(f in r and f in h for r, h in zip(ref_sets, hyp_sets))
        fp = sum(f not in r and f in h for r, h in zip(ref_sets, hyp_sets))
        fn = sum(f in r and f not in h for r, h in zip(ref_sets, hyp_sets))
        p, r, f1 = prf(tp, fp, fn)
        rows.append({"finding": f, "support": tp + fn, "predicted": tp + fp,
                     "precision": p, "recall": r, "f1": f1})
        TP, FP, FN = TP + tp, FP + fp, FN + fn
    per = pd.DataFrame(rows)
    p, r, f1 = prf(TP, FP, FN)
    sup = per[per.support > 0]
    ab_r = [bool(x) for x in ref_sets]
    ab_h = [bool(x) for x in hyp_sets]
    ap, ar, af = prf(sum(a and b for a, b in zip(ab_r, ab_h)),
                     sum(not a and b for a, b in zip(ab_r, ab_h)),
                     sum(a and not b for a, b in zip(ab_r, ab_h)))
    summary = {"micro_precision": p, "micro_recall": r, "micro_f1": f1,
               "macro_f1": float(sup.f1.mean()) if len(sup) else 0.0,
               "abnormal_precision": ap, "abnormal_recall": ar, "abnormal_f1": af,
               "exact_match": sum(a == b for a, b in zip(ref_sets, hyp_sets)) / max(1, len(ref_sets)),
               "n": len(ref_sets)}
    return per, summary


def micro_f1(ref_sets, hyp_sets):
    tp = sum(len(r & h) for r, h in zip(ref_sets, hyp_sets))
    fp = sum(len(h - r) for r, h in zip(ref_sets, hyp_sets))
    fn = sum(len(r - h) for r, h in zip(ref_sets, hyp_sets))
    return prf(tp, fp, fn)[2]


def abnormal_f1(ref_sets, hyp_sets):
    r = [bool(x) for x in ref_sets]
    h = [bool(x) for x in hyp_sets]
    return prf(sum(a and b for a, b in zip(r, h)), sum(not a and b for a, b in zip(r, h)),
               sum(a and not b for a, b in zip(r, h)))[2]


def bootstrap_ci(ref_sets, hyp_sets, n=2000, seed=0):
    """95% intervals for micro F1 and abnormal F1, resampling studies."""
    rng = random.Random(seed)
    k = len(ref_sets)
    mi, ab = [], []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        r = [ref_sets[i] for i in idx]
        h = [hyp_sets[i] for i in idx]
        mi.append(micro_f1(r, h))
        ab.append(abnormal_f1(r, h))
    q = lambda v: (sorted(v)[int(0.025 * n)], sorted(v)[int(0.975 * n) - 1])  # noqa: E731
    return {"micro_f1_ci": q(mi), "abnormal_f1_ci": q(ab)}


def paired_bootstrap(ref_sets, hyp_a, hyp_b, n=2000, seed=0):
    """B minus A on the same studies: mean difference, 95% interval, and the
    share of resamples where B is not better (a one-sided p-value)."""
    rng = random.Random(seed)
    k = len(ref_sets)
    out = {}
    for name, fn in (("micro_f1", micro_f1), ("abnormal_f1", abnormal_f1)):
        d = []
        for _ in range(n):
            idx = [rng.randrange(k) for _ in range(k)]
            r = [ref_sets[i] for i in idx]
            d.append(fn(r, [hyp_b[i] for i in idx]) - fn(r, [hyp_a[i] for i in idx]))
        d.sort()
        out[name] = {"diff": fn(ref_sets, hyp_b) - fn(ref_sets, hyp_a),
                     "ci": (d[int(0.025 * n)], d[int(0.975 * n) - 1]),
                     "p_not_better": sum(x <= 0 for x in d) / n}
    return out


def show(per, summary, title):
    print(f"\n{title}")
    print(f"  {'finding':20s} {'support':>7s} {'pred':>5s} {'prec':>6s} {'recall':>6s} {'F1':>6s}")
    for r in per.itertuples():
        if r.support or r.predicted:
            print(f"  {r.finding:20s} {r.support:7d} {r.predicted:5d} {r.precision:6.3f} "
                  f"{r.recall:6.3f} {r.f1:6.3f}")
    s = summary
    print(f"  micro P/R/F1 {s['micro_precision']:.3f}/{s['micro_recall']:.3f}/{s['micro_f1']:.3f} | "
          f"macro F1 {s['macro_f1']:.3f} | abnormal-vs-normal F1 {s['abnormal_f1']:.3f} | "
          f"same finding set {100 * s['exact_match']:.1f}% (n={s['n']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", help="predictions CSV with 'reference' and 'generated' columns")
    ap.add_argument("--lang", choices=["en", "bn"], default="en")
    ap.add_argument("--pred-b", help="second predictions CSV (same studies): paired comparison, "
                                     "B minus A (e.g. A = baseline, B = finding head)")
    ap.add_argument("--only-uids", help="CSV with a uid column (e.g. gold_test.csv): score only "
                                        "these studies (gold_usable == 1 if that column exists), "
                                        "so English and Bengali models are compared on the same 98")
    ap.add_argument("--check-mesh", help="manifest.csv: English labeler vs MeSH tags")
    ap.add_argument("--check-parallel", help="manifest_bn.csv: Bengali vs English labeler")
    ap.add_argument("--out", default=None, help="write the scores as JSON here")
    ap.add_argument("--show", default="", help="comma-separated findings: print studies where the "
                                               "two label sets disagree, with the sentences")
    ap.add_argument("--n", type=int, default=8, help="how many to print per finding (--show)")
    a, _ = ap.parse_known_args()
    results = {}

    if a.pred:
        d = pd.read_csv(a.pred, keep_default_na=False)
        if a.only_uids:
            keep = pd.read_csv(a.only_uids)
            if "gold_usable" in keep.columns:
                keep = keep[keep["gold_usable"] == 1]
            d = d[d["uid"].isin(set(keep["uid"]))]
            print(f"[subset] {len(d)} studies from {os.path.basename(a.only_uids)}")
        ref = [label(t, a.lang) for t in d["reference"]]
        hyp = [label(t, a.lang) for t in d["generated"]]
        per, s = compare(ref, hyp)
        s.update(bootstrap_ci(ref, hyp))
        show(per, s, f"Clinical efficacy: {os.path.basename(a.pred)} ({a.lang})")
        print(f"  95% CI: micro F1 {s['micro_f1_ci'][0]:.3f}-{s['micro_f1_ci'][1]:.3f} | "
              f"abnormal F1 {s['abnormal_f1_ci'][0]:.3f}-{s['abnormal_f1_ci'][1]:.3f}")
        results["pred"] = {"summary": s, "per_finding": per.to_dict("records")}
        if a.pred_b:
            b = pd.read_csv(a.pred_b, keep_default_na=False)
            b = b.set_index("uid").loc[d["uid"]]          # same studies, same order
            hyp_b = [label(t, a.lang) for t in b["generated"]]
            pb = paired_bootstrap(ref, hyp, hyp_b)
            print(f"\nPaired comparison, B = {a.pred_b} minus A = {a.pred} (same {len(ref)} studies):")
            for k, v in pb.items():
                print(f"  {k:12s} diff {v['diff']:+.3f}  95% CI {v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}  "
                      f"P(B not better) {v['p_not_better']:.3f}")
            results["paired"] = pb

    if a.check_mesh:
        d = pd.read_csv(a.check_mesh, keep_default_na=False)
        text = (d["findings"].astype(str) + " " + d["impression"].astype(str))
        mesh = d["mesh"].str.lower()
        truth = [{f for f, keys in MESH.items() if any(k in m for k in keys)} for m in mesh]
        got = [label(t, "en") for t in text]
        per, s = compare(truth, got)
        if a.show:
            show_disagreements(d["uid"].tolist(), text.tolist(), got, "en", None, truth, "en",
                               a.show.split(","), a.n, "labeler", "MeSH")
        show(per, s, "English labeler vs MeSH tags (findings + impression)")
        results["mesh"] = {"summary": s, "per_finding": per.to_dict("records")}

    if a.check_parallel:
        d = pd.read_csv(a.check_parallel, keep_default_na=False)
        for name, part in (("all", d), ("accepted", d[d.get("bn_status", "") == "accepted"])):
            if not len(part):
                continue
            en = [label(t, "en") for t in part["findings"]]
            bn = [label(t, "bn") for t in part["findings_bn"]]
            per, s = compare(en, bn)
            if a.show and name == "all":
                show_disagreements(part["uid"].tolist(), part["findings"].tolist(), en, "en",
                                   part["findings_bn"].tolist(), bn, "bn", a.show.split(","), a.n,
                                   "EN", "BN")
            show(per, s, f"Bengali labeler (Bengali text) vs English labeler (English text): "
                         f"{name} reports")
            results[f"parallel_{name}"] = {"summary": s, "per_finding": per.to_dict("records")}

    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)
        print(f"\n[saved] {a.out}")
    if not results:
        ap.print_help()


if __name__ == "__main__":
    main()
