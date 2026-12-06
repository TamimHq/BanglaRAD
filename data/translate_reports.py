#!/usr/bin/env python3
"""
translate_reports.py
====================
Build the Bengali report corpus for BanglaRAD from the English IU X-ray
reports in manifest.csv, using a MASK -> TRANSLATE -> SUBSTITUTE pipeline.

Why not just machine-translate the reports?
-------------------------------------------
A neural MT model will happily turn "pleural effusion" into an inconsistent
or wrong Bengali phrase, and it does so differently every time. Clinical
correctness depends on these terms being rendered EXACTLY and CONSISTENTLY.
So we:

  1. MASK   : find every controlled term from the lexicon in the English
              report and replace it with a neutral placeholder the MT model
              will pass through untouched  ("pleural effusion" -> " __T2__ ").
  2. TRANSLATE: machine-translate the masked English -> Bengali (NLLB-200).
  3. SUBSTITUTE: replace each placeholder with the lexicon's agreed Bengali
              rendering (translation or transliteration, per `preferred_form`).

The surrounding prose is translated fluently; the clinical vocabulary is
pinned to the verified lexicon. This makes the corpus reproducible and the
terminology auditable -- which is the whole point of contribution (2).

QA
--
The script reports, per run, how many placeholders survived the round trip.
If MT corrupts placeholders, that number drops and you must harden the
placeholder format before trusting the corpus. DO NOT skip the QA line.

Inputs
------
  manifest.csv                 (from prepare_iu_xray.py)
  lexicon/bn_radiology_terms.csv (the controlled lexicon)

Output
------
  manifest_bn.csv  = manifest + findings_bn, impression_bn, report_full_bn,
                     plus per-row placeholder-survival counts.

Usage (Kaggle GPU recommended)
------------------------------
  pip install transformers sentencepiece torch --quiet
  python translate_reports.py --limit 50      # smoke test first!
  python translate_reports.py                 # full corpus

Notes
-----
* Default model: facebook/nllb-200-distilled-600M (free, offline, eng_Latn->ben_Beng).
* Always run --limit 50 first and eyeball the output before the full pass.
* This produces a MACHINE-TRANSLATED corpus. It is a NOISY baseline that
  still requires human verification on a stratified sample before use.
"""

import argparse
import os
import re
import sys

import pandas as pd


# --------------------------------------------------------------------------- #
# Placeholder handling
# --------------------------------------------------------------------------- #
# Placeholders must (a) be unique, (b) survive subword tokenization and MT.
# Underscores + caps digits tend to pass through NLLB intact. The QA step
# verifies this empirically per run -- do not assume, check.
PH = lambda i: f" __T{i}__ "
PH_RE = re.compile(r"__T(\d+)__")


def load_lexicon(path, mask_categories):
    """Return terms (en_lower, bn) to MASK, sorted longest-first.

    Only rows whose `category` is in mask_categories are masked. Negation and
    descriptor terms are deliberately NOT masked: Bengali negation moves to the
    end of the clause ("no X" -> "X নেই"), so masking "no" as a fixed token
    strands it at the front and can flip a finding's meaning. The MT model
    handles negation and common descriptors correctly in context; the negation
    rows in the lexicon are for the labeler, not the translator."""
    lex = pd.read_csv(path)
    needed = {"id", "english_term", "category", "bn_translation",
              "bn_transliteration", "preferred_form"}
    missing = needed - set(lex.columns)
    if missing:
        sys.exit(f"[ERROR] lexicon missing columns: {missing}")

    terms = []
    for _, r in lex.iterrows():
        cat = str(r["category"]).strip().lower()
        if cat not in mask_categories:
            continue
        en = str(r["english_term"]).strip()
        if not en:
            continue
        pref = str(r["preferred_form"]).strip().lower()
        bn = str(r["bn_transliteration"] if pref == "transliteration"
                 else r["bn_translation"]).strip()
        if not bn or bn == "nan":
            bn = str(r["bn_translation"]).strip()
        terms.append((en.lower(), bn))
    # longest english term first to avoid partial-overlap masking
    terms.sort(key=lambda t: -len(t[0]))
    return terms


def mask(text, terms):
    """Replace lexicon terms with placeholders. Returns (masked_text, {idx: bn})."""
    if not isinstance(text, str) or not text.strip():
        return "", {}
    masked = text
    mapping = {}
    idx = 0
    for en, bn in terms:
        # word-boundary, case-insensitive
        pattern = re.compile(r"\b" + re.escape(en) + r"\b", re.IGNORECASE)
        if pattern.search(masked):
            masked = pattern.sub(PH(idx), masked)
            mapping[idx] = bn
            idx += 1
    return masked, mapping


def substitute(bn_text, mapping):
    """Replace placeholders with Bengali terms, dropping duplicate emissions.

    NLLB's beam search sometimes emits the same placeholder twice, which would
    print a clinical term twice. Only the first occurrence of each placeholder
    id is substituted; repeats are dropped.
    Returns (text, n_unique_survived, n_duplicates_dropped)."""
    seen = set()
    dups = 0

    def repl(m):
        nonlocal dups
        i = int(m.group(1))
        if i not in mapping:
            return ""            # mangled / unknown placeholder -> drop
        if i in seen:
            dups += 1
            return ""            # MT duplicated this placeholder -> drop repeat
        seen.add(i)
        return mapping[i]

    out = PH_RE.sub(repl, bn_text)
    out = re.sub(r"\s+", " ", out).strip()
    return out, len(seen), dups


_LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
_ANY_WORD = re.compile(r"\w+", re.UNICODE)


def latin_ratio(text):
    """Share of words in a Bengali output that are still Latin script."""
    if not isinstance(text, str) or not text.strip():
        return 0.0
    words = _ANY_WORD.findall(text)
    if not words:
        return 0.0
    return len(_LATIN_WORD.findall(text)) / len(words)


# --------------------------------------------------------------------------- #
def build_translator(model_name, device, batch_size):
    """Return a function: list[str] -> list[str] (eng_Latn -> ben_Beng)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    print(f"[model] loading {model_name} on {device} ...")
    tok = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device).eval()
    bos = tok.convert_tokens_to_ids("ben_Beng")

    @torch.inference_mode()
    def translate(texts):
        out = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True,
                      truncation=True, max_length=256).to(device)
            gen = model.generate(**enc, forced_bos_token_id=bos,
                                 max_length=256, num_beams=4)
            out.extend(tok.batch_decode(gen, skip_special_tokens=True))
        return out

    return translate


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    default_dir = ("/kaggle/working/iu_xray_processed"
                   if os.path.isdir("/kaggle/working") else "./iu_xray_processed")
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--manifest", default=os.path.join(default_dir, "manifest.csv"))
    ap.add_argument("--lexicon", default=os.path.join(here, "lexicon", "bn_radiology_terms.csv"))
    ap.add_argument("--out", default=os.path.join(default_dir, "manifest_bn.csv"))
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="Smoke-test on first N rows.")
    ap.add_argument("--mask-categories", default="finding,anatomy",
                    help="Comma-separated lexicon categories to MASK. Negation and "
                         "descriptor are left to MT on purpose (see load_lexicon).")
    ap.add_argument("--max-latin", type=float, default=0.10,
                    help="Max share of Latin-script words before a report fails QA.")
    ap.add_argument("--device", default=None, help="cuda / cpu (auto if unset).")
    args, _ = ap.parse_known_args()
    mask_categories = {c.strip().lower() for c in args.mask_categories.split(",") if c.strip()}

    for p in (args.manifest, args.lexicon):
        if not os.path.isfile(p):
            sys.exit(f"[ERROR] not found: {p}")

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("[warn] running on CPU -- this will be slow. Use a Kaggle GPU session.")

    df = pd.read_csv(args.manifest)
    if args.limit:
        df = df.head(args.limit).copy()
    terms = load_lexicon(args.lexicon, mask_categories)
    print(f"[lexicon] {len(terms)} terms to mask "
          f"(categories: {', '.join(sorted(mask_categories))})")
    print(f"[data] translating {len(df)} studies")

    translate = build_translator(args.model, device, args.batch_size)

    def run_field(series):
        masked, maps = [], []
        for t in series.fillna(""):
            m, mp = mask(t, terms)
            masked.append(m)
            maps.append(mp)
        bn_raw = translate(masked)
        bn_final, survived, expected, dups = [], [], [], []
        for raw, mp in zip(bn_raw, maps):
            txt, s, d = substitute(raw, mp)
            bn_final.append(txt)
            survived.append(s)
            expected.append(len(mp))
            dups.append(d)
        return bn_final, survived, expected, dups

    find_bn, find_surv, find_exp, find_dup = run_field(df["findings"])
    df["findings_bn"] = find_bn

    if "impression" in df.columns:
        imp_bn, imp_surv, imp_exp, imp_dup = run_field(df["impression"])
        df["impression_bn"] = imp_bn
    else:
        imp_bn = [""] * len(df)
        imp_surv = imp_exp = imp_dup = [0] * len(df)

    df["report_full_bn"] = (df["findings_bn"].fillna("") + " "
                            + df.get("impression_bn", pd.Series([""] * len(df))).fillna("")).str.strip()

    tot_exp = sum(find_exp) + sum(imp_exp)
    tot_surv = sum(find_surv) + sum(imp_surv)
    tot_dup = sum(find_dup) + sum(imp_dup)
    rate = (100.0 * tot_surv / tot_exp) if tot_exp else 100.0

    # Per-report QA columns, so problem reports can be excluded or reviewed.
    # bn_lost_terms : clinical terms whose placeholder did not survive MT
    #                 (the finding is silently missing from the Bengali).
    # bn_latin_ratio: share of words still in Latin script (untranslated English).
    df["bn_lost_terms"] = [(fe - fs) + (ie - is_)
                           for fe, fs, ie, is_ in zip(find_exp, find_surv, imp_exp, imp_surv)]
    df["bn_latin_ratio"] = df["report_full_bn"].map(latin_ratio).round(3)
    df["bn_qa_ok"] = ((df["bn_lost_terms"] == 0)
                      & (df["bn_latin_ratio"] <= args.max_latin)).astype(int)

    df.to_csv(args.out, index=False)

    print("\n" + "=" * 68)
    print("BENGALI CORPUS BUILT")
    print("=" * 68)
    print(f"studies translated        : {len(df)}")
    print(f"placeholders expected     : {tot_exp}")
    print(f"placeholders survived MT  : {tot_surv}  ({rate:.1f}%)   <-- QA metric")
    print(f"duplicate masks dropped   : {tot_dup}")
    n_lost = int((df["bn_lost_terms"] > 0).sum())
    n_leak = int((df["bn_latin_ratio"] > args.max_latin).sum())
    print(f"reports with a lost term  : {n_lost}")
    print(f"reports with English leak : {n_leak}  (> {args.max_latin:.0%} Latin words)")
    print(f"reports passing QA        : {int(df['bn_qa_ok'].sum())} / {len(df)}")
    print(f"output                    : {args.out}")
    print("-" * 68)
    if rate < 95:
        print("[warn] placeholder survival < 95% -- MT is corrupting masks.")
        print("       Harden the placeholder format before trusting this corpus.")
    print("\nSAMPLE (first 2):")
    for _, r in df.head(2).iterrows():
        print("-" * 68)
        print("EN:", str(r["findings"])[:150])
        print("BN:", str(r["findings_bn"])[:150])
    print("=" * 68)
    print("\nThis is a MACHINE-TRANSLATED corpus: a noisy baseline. Verify a")
    print("stratified sample with a clinician before using it for training.\n")


if __name__ == "__main__":
    main()
