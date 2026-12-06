#!/usr/bin/env python3
"""
mine_sentences.py
=================
Find the most frequent sentences in the IU X-ray reports, to fill the
translation memory (lexicon/translation_memory.csv) from real data.

Radiology reports are highly templated, so a small number of sentences
covers a large share of the corpus. Each frequent sentence needs only ONE
verified Bengali translation, reused everywhere it appears.

Splitting and normalization are identical to translate_reports.py, so a
sentence mined here matches the memory lookup exactly.

Output
------
sentence_frequency.csv : sentence, count, share, cumulative share, whether it
                         is already in the translation memory
Console                : coverage of the top 25/50/100/200 sentences and the
                         most frequent sentences not yet in memory

Usage
-----
    python mine_sentences.py                 # uses the Kaggle manifest
    python mine_sentences.py --top 100       # print more
"""

import argparse
import os
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from translate_reports import REDACT, load_tm, norm_sentence, split_sentences  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    default_dir = ("/kaggle/working/iu_xray_processed"
                   if os.path.isdir("/kaggle/working") else "./iu_xray_processed")
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--manifest", default=os.path.join(default_dir, "manifest.csv"))
    ap.add_argument("--tm", default=os.path.join(here, "lexicon", "translation_memory.csv"))
    ap.add_argument("--out", default=os.path.join(default_dir, "sentence_frequency.csv"))
    ap.add_argument("--top", type=int, default=60, help="How many missing sentences to print.")
    args, _ = ap.parse_known_args()

    if not os.path.isfile(args.manifest):
        sys.exit(f"[ERROR] manifest not found: {args.manifest}")
    df = pd.read_csv(args.manifest)
    tm = load_tm(args.tm)

    counts, example, damaged = Counter(), {}, Counter()
    for col in ("findings", "impression"):
        # use the marked copy if present, so de-identification damage is skipped
        src = f"{col}_marked" if f"{col}_marked" in df.columns else col
        if src not in df.columns:
            continue
        for text in df[src].dropna():
            for s in split_sentences(str(text)):
                if REDACT in s:
                    k = norm_sentence(s.replace(REDACT, " "))
                    if any(ch.isalnum() for ch in k):
                        damaged[k] += 1
                    continue
                k = norm_sentence(s)
                if k:
                    counts[k] += 1
                    example.setdefault(k, s)

    total = sum(counts.values())
    rows, cum = [], 0
    for k, c in counts.most_common():
        cum += c
        rows.append({"sentence": example[k], "key": k, "count": c,
                     "share": round(c / total, 5), "cumulative_share": round(cum / total, 4),
                     "in_memory": int(k in tm)})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)

    in_mem = int(out.loc[out.in_memory == 1, "count"].sum())
    print("=" * 72)
    print("SENTENCE FREQUENCY")
    print("=" * 72)
    print(f"sentences (total)        : {total}")
    print(f"unique sentences         : {len(counts)}")
    print(f"skipped, de-id damaged   : {sum(damaged.values())}  "
          f"(e.g. {', '.join(repr(k) for k, _ in damaged.most_common(3))})")
    print(f"covered by memory now    : {in_mem}  ({100 * in_mem / total:.1f}%)  "
          f"from {len(tm)} entries")
    for n in (25, 50, 100, 200):
        if n <= len(out):
            print(f"top {n:>3} sentences cover  : {100 * out.cumulative_share.iloc[n - 1]:.1f}%")
    print("-" * 72)
    missing = out[out.in_memory == 0].head(args.top)
    print(f"MOST FREQUENT SENTENCES NOT YET IN MEMORY (top {len(missing)}):")
    for _, r in missing.iterrows():
        if r["key"] and r["key"][0].isdigit() and len(r["key"]) <= 3:
            continue   # list numbers are handled by rule
        print(f"{r['count']:>5}  {r['sentence']}")
    print("=" * 72)
    print(f"full table -> {args.out}")


if __name__ == "__main__":
    main()
