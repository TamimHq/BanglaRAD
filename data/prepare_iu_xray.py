#!/usr/bin/env python3
"""
prepare_iu_xray.py
==================
Prepare the IU X-ray (Open-i) dataset from the Kaggle packaging
`raddar/chest-xrays-indiana-university` into a clean manifest for
chest X-ray radiology report generation.

What it does
------------
1. Locates the dataset + image folder (works on Kaggle or locally).
2. Joins `indiana_reports.csv` + `indiana_projections.csv` on `uid`.
3. Keeps studies that have (a) a frontal view image that exists on disk
   and (b) a non-empty `findings` section (the generation target).
4. Cleans report text (de-identification tokens, whitespace, boilerplate).
5. Builds a REPRODUCIBLE, patient-level (uid-level) 7:1:2 split.
   One uid == one study == one patient in IU X-ray, so splitting on uid
   is a patient-level split -> no leakage.
6. Writes:
     - manifest.csv      (one row per study, with split label + paths + text)
     - splits.json       (the uid lists per split, for exact reproducibility)
   and prints dataset statistics.

Usage
-----
Kaggle (add the dataset as Input, then in a notebook cell):
    !python prepare_iu_xray.py

Local:
    python prepare_iu_xray.py \
        --data-root /path/to/chest-xrays-indiana-university \
        --out-dir   ./iu_xray_processed

Options:
    --seed 42            reproducible split seed
    --ratios 0.7 0.1 0.2 train/val/test
    --max-studies N      debug: only process first N studies
"""

import argparse
import json
import os
import re
import sys
from glob import glob

import pandas as pd


# --------------------------------------------------------------------------- #
# Path discovery
# --------------------------------------------------------------------------- #
DEFAULT_KAGGLE_ROOT = "/kaggle/input/chest-xrays-indiana-university"
DEFAULT_KAGGLE_OUT = "/kaggle/working/iu_xray_processed"


def discover_paths(data_root):
    """Find the two CSVs and the images directory under data_root, robustly."""
    if data_root is None:
        data_root = DEFAULT_KAGGLE_ROOT if os.path.isdir(DEFAULT_KAGGLE_ROOT) else "."

    if not os.path.isdir(data_root):
        sys.exit(f"[ERROR] data root not found: {data_root}\n"
                 f"        On Kaggle, add the dataset as Input first.")

    def find_one(pattern):
        hits = glob(os.path.join(data_root, "**", pattern), recursive=True)
        return hits[0] if hits else None

    reports_csv = find_one("indiana_reports.csv")
    projections_csv = find_one("indiana_projections.csv")

    if reports_csv is None or projections_csv is None:
        sys.exit(f"[ERROR] Could not find the CSVs under {data_root}.\n"
                 f"        reports_csv={reports_csv}\n"
                 f"        projections_csv={projections_csv}")

    # The images live in a folder called images_normalized (usually under images/).
    img_dirs = glob(os.path.join(data_root, "**", "images_normalized"), recursive=True)
    if not img_dirs:
        # fall back: any folder that contains .png files
        pngs = glob(os.path.join(data_root, "**", "*.png"), recursive=True)
        if not pngs:
            sys.exit(f"[ERROR] No PNG images found under {data_root}.")
        images_dir = os.path.dirname(pngs[0])
    else:
        images_dir = img_dirs[0]

    return reports_csv, projections_csv, images_dir


# --------------------------------------------------------------------------- #
# Column handling (defensive: CSV headers can vary slightly)
# --------------------------------------------------------------------------- #
def pick_col(df, *candidates):
    """Return the actual column name matching one of `candidates` (case-insensitive)."""
    lower = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


# --------------------------------------------------------------------------- #
# Text cleaning
# --------------------------------------------------------------------------- #
_XXXX = re.compile(r"\bX{2,}\b")          # de-identified tokens: XXXX, XX, XXXXX ...
_WS = re.compile(r"\s+")
_DOTS = re.compile(r"\.\s*\.(\s*\.)*")     # collapse runs of dots left by redaction


REDACT = "⟦R⟧"   # marks where de-identification removed words (see mark_text)


def mark_text(value):
    """Like clean_text, but leaves a marker where XXXX was removed.

    IU X-ray's automatic de-identification also replaced some ordinary words
    with XXXX, so removing them leaves broken sentences ("The XXXX are intact"
    -> "The are intact."). The marked copy lets later steps flag those
    sentences instead of treating them as normal English."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = _XXXX.sub(f" {REDACT} ", str(value))
    text = _WS.sub(" ", text)
    return text.strip()


def clean_text(value):
    """Normalise a report field: drop de-id tokens, collapse whitespace/dots."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value)
    text = _XXXX.sub(" ", text)            # remove redaction placeholders
    text = _DOTS.sub(".", text)            # ". . ." -> "."
    text = _WS.sub(" ", text)              # collapse whitespace
    return text.strip()


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def make_split(uids, ratios, seed):
    """Deterministic patient-level split. Returns {uid: 'train'|'val'|'test'}."""
    import random

    tr, va, te = ratios
    assert abs(tr + va + te - 1.0) < 1e-6, "ratios must sum to 1.0"

    uids = sorted(set(uids))               # sort first so seed fully determines order
    rng = random.Random(seed)
    rng.shuffle(uids)

    n = len(uids)
    n_tr = int(round(n * tr))
    n_va = int(round(n * va))
    train = set(uids[:n_tr])
    val = set(uids[n_tr:n_tr + n_va])
    test = set(uids[n_tr + n_va:])

    label = {}
    for u in train:
        label[u] = "train"
    for u in val:
        label[u] = "val"
    for u in test:
        label[u] = "test"
    return label


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Prepare IU X-ray (Kaggle raddar) manifest.")
    ap.add_argument("--data-root", default=None,
                    help="Dataset root (default: Kaggle mount, else current dir).")
    ap.add_argument("--out-dir", default=None,
                    help="Output dir (default: /kaggle/working/... on Kaggle, else ./iu_xray_processed).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.1, 0.2),
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--max-studies", type=int, default=None,
                    help="Debug: cap number of studies processed.")
    args = ap.parse_args()

    out_dir = args.out_dir or (DEFAULT_KAGGLE_OUT
                               if os.path.isdir("/kaggle/working") else "./iu_xray_processed")
    os.makedirs(out_dir, exist_ok=True)

    reports_csv, projections_csv, images_dir = discover_paths(args.data_root)
    print(f"[paths] reports      : {reports_csv}")
    print(f"[paths] projections  : {projections_csv}")
    print(f"[paths] images_dir   : {images_dir}")
    print(f"[paths] out_dir      : {out_dir}")

    reports = pd.read_csv(reports_csv)
    proj = pd.read_csv(projections_csv)

    # Resolve column names defensively.
    r_uid = pick_col(reports, "uid")
    c_find = pick_col(reports, "findings")
    c_imp = pick_col(reports, "impression")
    c_ind = pick_col(reports, "indication")
    c_mesh = pick_col(reports, "MeSH", "mesh", "Problems", "problems")

    p_uid = pick_col(proj, "uid")
    p_file = pick_col(proj, "filename", "image", "file")
    p_view = pick_col(proj, "projection", "view")

    for name, col in [("reports.uid", r_uid), ("reports.findings", c_find),
                      ("proj.uid", p_uid), ("proj.filename", p_file),
                      ("proj.projection", p_view)]:
        if col is None:
            sys.exit(f"[ERROR] required column missing: {name}. "
                     f"Found columns: reports={list(reports.columns)} proj={list(proj.columns)}")

    # Index available image files on disk once (fast membership test).
    available = set(os.listdir(images_dir))

    # Group projection rows by uid -> collect frontal/lateral filenames that exist.
    proj[p_view] = proj[p_view].astype(str)
    frontal_by_uid, lateral_by_uid = {}, {}
    for _, row in proj.iterrows():
        uid = row[p_uid]
        fname = str(row[p_file]).strip()
        view = row[p_view].strip().lower()
        if fname not in available:
            continue
        if "frontal" in view:
            frontal_by_uid.setdefault(uid, []).append(fname)
        elif "lateral" in view:
            lateral_by_uid.setdefault(uid, []).append(fname)
        else:  # unknown view label -> treat as candidate frontal
            frontal_by_uid.setdefault(uid, []).append(fname)

    # Build records, applying filters and counting drops.
    records = []
    drop_no_frontal = drop_no_findings = 0
    uids_iter = list(reports[r_uid].unique())
    if args.max_studies:
        uids_iter = uids_iter[:args.max_studies]

    reports_by_uid = reports.set_index(r_uid, drop=False)

    for uid in uids_iter:
        if uid not in frontal_by_uid:
            drop_no_frontal += 1
            continue
        try:
            rrow = reports_by_uid.loc[uid]
        except KeyError:
            continue
        if isinstance(rrow, pd.DataFrame):   # duplicate uid -> take first
            rrow = rrow.iloc[0]

        findings = clean_text(rrow[c_find]) if c_find else ""
        impression = clean_text(rrow[c_imp]) if c_imp else ""
        indication = clean_text(rrow[c_ind]) if c_ind else ""
        mesh = clean_text(rrow[c_mesh]) if c_mesh else ""

        if not findings:                     # findings is the generation target
            drop_no_findings += 1
            continue

        frontal = frontal_by_uid[uid][0]     # primary input image
        laterals = lateral_by_uid.get(uid, [])

        records.append({
            "uid": uid,
            "frontal_filename": frontal,
            "frontal_path": os.path.join(images_dir, frontal),
            "lateral_filenames": ";".join(laterals),
            "n_images": 1 + len(laterals),
            "findings": findings,
            "impression": impression,
            "findings_marked": mark_text(rrow[c_find]) if c_find else "",
            "impression_marked": mark_text(rrow[c_imp]) if c_imp else "",
            "indication": indication,
            "mesh": mesh,
            "report_full": (findings + " " + impression).strip(),
        })

    if not records:
        sys.exit("[ERROR] No studies survived filtering — check paths/columns.")

    df = pd.DataFrame(records)

    # Patient-level split on uid.
    label = make_split(df["uid"].tolist(), tuple(args.ratios), args.seed)
    df["split"] = df["uid"].map(label)

    # Save outputs.
    manifest_path = os.path.join(out_dir, "manifest.csv")
    df.to_csv(manifest_path, index=False)

    splits = {s: sorted(int(u) if str(u).isdigit() else u
                        for u in df.loc[df.split == s, "uid"])
              for s in ("train", "val", "test")}
    with open(os.path.join(out_dir, "splits.json"), "w") as f:
        json.dump({"seed": args.seed, "ratios": list(args.ratios), "splits": splits}, f, indent=2)

    # ------------------------------------------------------------------ #
    # Stats
    # ------------------------------------------------------------------ #
    def word_len(s):
        return len(str(s).split())

    n = len(df)
    counts = df["split"].value_counts().to_dict()
    avg_find = df["findings"].map(word_len).mean()
    avg_full = df["report_full"].map(word_len).mean()
    # crude "normal" heuristic: short findings with a negation cue
    normal_mask = df["findings"].str.lower().str.contains(
        r"no acute|normal|clear|no evidence", regex=True, na=False)
    pct_normal = 100.0 * normal_mask.mean()

    print("\n" + "=" * 60)
    print("IU X-ray prepared")
    print("=" * 60)
    print(f"studies kept              : {n}")
    print(f"  dropped (no frontal img): {drop_no_frontal}")
    print(f"  dropped (no findings)   : {drop_no_findings}")
    print(f"split (train/val/test)    : "
          f"{counts.get('train', 0)}/{counts.get('val', 0)}/{counts.get('test', 0)}")
    print(f"avg findings length       : {avg_find:.1f} words")
    print(f"avg full report length    : {avg_full:.1f} words")
    print(f"~normal reports           : {pct_normal:.1f}%")
    print(f"studies with lateral view : {(df['n_images'] > 1).sum()}")
    print("-" * 60)
    print(f"manifest -> {manifest_path}")
    print(f"splits   -> {os.path.join(out_dir, 'splits.json')}")
    print("=" * 60)

    # Sanity checks (fail loud if something is off).
    assert df["uid"].is_unique, "uid should be unique per study"
    overlap = (set(splits["train"]) & set(splits["val"])) | \
              (set(splits["train"]) & set(splits["test"])) | \
              (set(splits["val"]) & set(splits["test"]))
    assert not overlap, f"split leakage detected: {list(overlap)[:5]}"
    print("[ok] no split overlap, uids unique.\n")


if __name__ == "__main__":
    main()
