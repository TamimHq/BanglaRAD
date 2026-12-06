#!/usr/bin/env python3
"""
normalize_tags_v2.py
====================
v2 of the IU X-ray MeSH tag normalizer.

What changed from v1
--------------------
v1 stripped severity (mild/moderate/...) and applied a small alias map.
That fixed cardiomegaly (112 -> 265) but left the clinically important
findings fragmented by SIDE:

    pulmonary atelectasis/base/bilateral  50
    pulmonary atelectasis/base/left       49   -> all the same finding
    pulmonary atelectasis/base/right      24
    pulmonary atelectasis                 22

v2 demotes LATERALITY (left/right/bilateral) and POSITION (base/apex/...)
from being part of the LABEL to being separate ATTRIBUTE columns -- the
same choice CheXpert makes. You keep the information, but "pleural
effusion" becomes one class with enough test support to evaluate.

Evaluation protocol this enables:
  1. Detection : did the model report the finding at all?  (per-label F1)
  2. Laterality: GIVEN correct detection, did it get the side right?
Report them separately. Do not average them into one number.

Outputs (in --out-dir)
----------------------
  labels.csv        uid, split, flags, lbl::<label>, lat::<label> (side string)
  label_vocab.csv   counts by split, eval flag, what was merged in
  alias_map.csv     EDITABLE merge decisions -> have a clinician sign off
  merge_report.csv  v1-style label -> v2 label, showing the gain

Usage
-----
  python normalize_tags_v2.py
  python normalize_tags_v2.py --keep-laterality-in-label   # v1 behaviour
"""

import argparse
import os
import re
import sys
from collections import Counter, defaultdict

import pandas as pd


# --------------------------------------------------------------------------- #
# Configuration -- CLINICAL JUDGEMENTS. Review these with a radiologist.
# --------------------------------------------------------------------------- #

# Stripped from the label entirely (not clinically distinguishing for detection).
SEVERITY = {
    "mild", "moderate", "severe", "minimal", "slight", "marked",
    "small", "large", "borderline", "trace", "minor", "extensive",
    "multiple", "focal", "diffuse", "chronic", "acute", "streaky",
}

# Demoted to the `laterality` attribute.
LATERALITY = {"left", "right", "bilateral", "biapical", "unilateral"}

# Demoted to the `position` attribute (anatomical sub-location).
POSITION = {
    "base", "bases", "apex", "apical", "upper lobe", "lower lobe",
    "middle lobe", "lingula", "retrocardiac", "perihilar", "basilar",
}

# Synonym merges applied AFTER stripping. Each line asserts two tags are
# the same finding. EDIT THIS WITH A CLINICIAN.
SYNONYM_MAP = {
    "pulmonary emphysema": "emphysema",
    "aorta, thoracic/tortuous": "aorta/tortuous",
    "aorta, thoracic/calcinosis": "calcinosis/aorta",
    "aorta/calcinosis": "calcinosis/aorta",
    "atherosclerosis/aorta, thoracic": "atherosclerosis/aorta",
    "thoracic vertebrae/spondylosis": "spondylosis/thoracic vertebrae",
    "lung/hyperdistention": "lung/hyperdistention",   # kept distinct from emphysema
    # --- Proposed, NOT enabled. Uncomment only with clinical sign-off: ---
    # "cardiac shadow/enlarged": "cardiomegaly",
    # "thoracic vertebrae/degenerative": "spine/degenerative",
}

NORMAL_TAGS = {"normal"}
UNLABELED_TAGS = {"no indexing"}
QUALITY_TAGS = {"technical quality of image unsatisfactory"}


# --------------------------------------------------------------------------- #
def normalize_tag(raw, keep_laterality=False):
    """
    Normalize one raw tag.
    Returns (canonical_label, laterality, position) -- any may be ''.
    """
    t = str(raw).strip().lower()
    t = re.sub(r"\s+", " ", t)
    if not t:
        return "", "", ""

    parts = [p.strip() for p in t.split("/") if p.strip()]

    lat, pos, kept = "", "", []
    for p in parts:
        if p in SEVERITY:
            continue
        if p in LATERALITY and not keep_laterality:
            lat = p if not lat else ("bilateral" if lat != p else lat)
            continue
        if p in POSITION:
            pos = p if not pos else pos
            continue
        kept.append(p)

    if not kept:
        return "", lat, pos

    label = "/".join(kept)
    label = SYNONYM_MAP.get(label, label)
    return label, lat, pos


def split_tags(cell):
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    return [t for t in str(cell).split(";") if t.strip()]


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    default_dir = ("/kaggle/working/iu_xray_processed"
                   if os.path.isdir("/kaggle/working") else "./iu_xray_processed")
    ap.add_argument("--manifest", default=os.path.join(default_dir, "manifest.csv"))
    ap.add_argument("--out-dir", default=default_dir)
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--min-test-support", type=int, default=20)
    ap.add_argument("--keep-laterality-in-label", action="store_true",
                    help="v1 behaviour: keep left/right/bilateral inside the label.")
    args, _ = ap.parse_known_args()      # tolerant of Jupyter's -f kernel.json

    if not os.path.isfile(args.manifest):
        sys.exit(f"[ERROR] manifest not found: {args.manifest}")
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.manifest)
    for col in ("uid", "split", "mesh"):
        if col not in df.columns:
            sys.exit(f"[ERROR] manifest missing '{col}'. Found: {list(df.columns)}")

    keep_lat = args.keep_laterality_in_label

    total_counts = Counter()
    split_counts = defaultdict(Counter)
    variants = defaultdict(set)
    per_study = []

    for _, row in df.iterrows():
        uid, split = row["uid"], row["split"]
        raw_tags = split_tags(row["mesh"])

        is_normal = is_lowq = False
        is_unlabeled = len(raw_tags) == 0
        labels = {}                      # label -> laterality string

        for raw in raw_tags:
            r = str(raw).strip().lower()
            if r in NORMAL_TAGS:
                is_normal = True
                continue
            if r in UNLABELED_TAGS:
                is_unlabeled = True
                continue
            if r in QUALITY_TAGS:
                is_lowq = True
                continue

            canon, lat, _pos = normalize_tag(raw, keep_laterality=keep_lat)
            if not canon:
                continue
            # If the same finding appears with two sides, record bilateral.
            if canon in labels and lat and labels[canon] and labels[canon] != lat:
                labels[canon] = "bilateral"
            else:
                labels[canon] = labels.get(canon) or lat
            variants[canon].add(r)

        for lab in labels:
            total_counts[lab] += 1
            split_counts[lab][split] += 1

        per_study.append((uid, split, is_normal, is_unlabeled, is_lowq, labels))

    label_set = sorted([l for l, c in total_counts.items() if c >= args.min_count],
                       key=lambda l: -total_counts[l])
    if not label_set:
        sys.exit("[ERROR] no labels passed --min-count.")

    # Multi-hot matrix + laterality attribute columns.
    rows = []
    for uid, split, is_normal, is_unlab, is_lowq, labels in per_study:
        rec = {
            "uid": uid, "split": split,
            "normal": int(is_normal),
            "unlabeled": int(is_unlab),
            "low_quality": int(is_lowq),
            "n_labels": len(set(labels) & set(label_set)),
        }
        for lab in label_set:
            rec[f"lbl::{lab}"] = int(lab in labels)
            rec[f"lat::{lab}"] = labels.get(lab, "") if lab in labels else ""
        rows.append(rec)

    labels_df = pd.DataFrame(rows)
    labels_path = os.path.join(args.out_dir, "labels.csv")
    labels_df.to_csv(labels_path, index=False)

    vocab_rows = []
    for lab in label_set:
        sc = split_counts[lab]
        test_n = sc.get("test", 0)
        vocab_rows.append({
            "label": lab,
            "total": total_counts[lab],
            "train": sc.get("train", 0),
            "val": sc.get("val", 0),
            "test": test_n,
            "reliably_evaluable": int(test_n >= args.min_test_support),
            "n_variants_merged": len(variants[lab]),
            "merged_from": " | ".join(sorted(variants[lab])),
        })
    vocab_df = pd.DataFrame(vocab_rows)
    vocab_path = os.path.join(args.out_dir, "label_vocab.csv")
    vocab_df.to_csv(vocab_path, index=False)

    alias_rows = [{"raw_variant": v, "canonical_label": lab,
                   "reviewed_by_clinician": "", "agree_yes_no": "", "notes": ""}
                  for lab in label_set for v in sorted(variants[lab]) if v != lab]
    alias_path = os.path.join(args.out_dir, "alias_map.csv")
    pd.DataFrame(alias_rows).to_csv(alias_path, index=False)

    merge_rows = [{"canonical_label": lab, "n_raw_variants": len(variants[lab]),
                   "total": total_counts[lab], "test": split_counts[lab].get("test", 0),
                   "raw_variants": " | ".join(sorted(variants[lab]))}
                  for lab in label_set if len(variants[lab]) > 1]
    merge_path = os.path.join(args.out_dir, "merge_report.csv")
    pd.DataFrame(merge_rows).to_csv(merge_path, index=False)

    # ------------------------------------------------------------------ #
    n = len(labels_df)
    evaluable = vocab_df[vocab_df.reliably_evaluable == 1]
    n_normal = int(labels_df["normal"].sum())
    n_nolabel = int((labels_df["n_labels"] == 0).sum())

    print("\n" + "=" * 78)
    print(f"TAG NORMALIZATION v2   (laterality {'IN label' if keep_lat else 'as ATTRIBUTE'})")
    print("=" * 78)
    print(f"studies                       : {n}")
    print(f"  normal                      : {n_normal}  ({100*n_normal/n:.1f}%)")
    print(f"  zero labels in label set    : {n_nolabel}  ({100*n_nolabel/n:.1f}%)")
    print(f"raw distinct tags             : {len(total_counts)}")
    print(f"labels kept (count >= {args.min_count:<3})     : {len(label_set)}")
    print(f"  RELIABLY EVALUABLE (test>={args.min_test_support}): {len(evaluable)}")
    print(f"mean labels / study           : {labels_df['n_labels'].mean():.2f}")
    print("-" * 78)
    print(f"{'label':<40}{'total':>7}{'train':>7}{'val':>6}{'test':>6}{'mrg':>5}{'eval':>6}")
    print("-" * 78)
    for _, r in vocab_df.iterrows():
        flag = "ok" if r.reliably_evaluable else "LOW"
        print(f"{r.label[:39]:<40}{r.total:>7}{r.train:>7}{r['val']:>6}"
              f"{r.test:>6}{r.n_variants_merged:>5}{flag:>6}")
    print("-" * 78)
    print(f"labels    -> {labels_path}")
    print(f"vocab     -> {vocab_path}")
    print(f"alias map -> {alias_path}   <-- clinician sign-off")
    print(f"merges    -> {merge_path}")
    print("=" * 78)
    print("\nEvaluate detection (per-label F1) and laterality accuracy SEPARATELY.")
    print("Report support counts beside every per-class score.\n")


if __name__ == "__main__":
    main()
