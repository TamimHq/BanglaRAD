#!/usr/bin/env python3
"""
translate_reports.py
====================
English -> Bengali radiology report translation for BanglaRAD, with a
SELF-VERIFYING RETRY LOOP.

For every report field (findings, impression):

    mask -> translate (strategy k) -> substitute -> repair -> VERIFY
                 ^                                              |
                 |            fail (penalty): try k+1           |
                 +----------------------------------------------+
    pass (reward)          -> accept
    all strategies failed  -> keep the best-scoring attempt, flag for review

Pipeline steps
--------------
mask       : clinical terms (finding/anatomy rows of the lexicon) are replaced
             by placeholders so the MT model cannot mistranslate them.
translate  : NLLB-200, eng_Latn -> ben_Beng.
substitute : placeholders -> verified Bengali terms (duplicates dropped).
repair     : any English word left in the output that matches a lexicon term
             (finding/anatomy/descriptor) is replaced with its Bengali form.
             Negation words are never touched -- MT places them correctly.

Verifier (hard gates -- any failure triggers a retry)
-----------------------------------------------------
lost_term     : a masked clinical term did not come back   (finding dropped)
negation      : a negated English sentence has no Bengali negation; a positive
                sentence gained one; "না ... আছে"; or a sentence starts with "না"
english_leak  : share of English words > --max-latin
length        : Bengali/English word ratio outside [0.4, 2.5] (cut off or looping)

Reward (ranks attempts; 1.0 = perfect)
--------------------------------------
    1 - 0.5*lost_frac - 0.4*negation_frac - 1.0*latin_ratio
      - 0.2*length_bad - 0.05*duplicates_dropped

What this is and is not
-----------------------
This is verify-and-retry (best-of-N with a verifier). The MT model's weights
are NOT updated; the reward only chooses between attempts. The verifier
catches the failure modes it checks for and nothing else: a fluent but wrong
translation of a term outside the lexicon will pass. A clinician still needs
to review a stratified sample.

Usage (Kaggle GPU)
------------------
    pip install -q transformers sentencepiece
    python translate_reports.py --limit 50     # smoke test
    python translate_reports.py                # full corpus

Outputs
-------
manifest_bn.csv       manifest + Bengali text + per-report QA columns
bn_attempt_log.csv    every attempt with its reward and failure reasons
"""

import argparse
import os
import re
import sys
import unicodedata
from collections import Counter

import pandas as pd


# --------------------------------------------------------------------------- #
# Retry strategies, tried in order. Only reports that fail are retried.
# --------------------------------------------------------------------------- #
STRATEGIES = [
    {"name": "beam4", "split": False,
     "gen": {"num_beams": 4}},
    {"name": "beam8_norepeat", "split": False,
     "gen": {"num_beams": 8, "no_repeat_ngram_size": 3, "repetition_penalty": 1.2}},
    {"name": "sentence_beam5", "split": True,
     "gen": {"num_beams": 5}},
    {"name": "sentence_beam8_norepeat", "split": True,
     "gen": {"num_beams": 8, "no_repeat_ngram_size": 3, "repetition_penalty": 1.2}},
    # Last resort, only for reports where a masked term kept getting dropped:
    # stop masking that term and let the model translate it itself. The term
    # is recorded in bn_unmasked_terms so a reviewer can check it first.
    {"name": "sentence_beam5_unmask_lost", "split": True, "unmask_lost": True,
     "gen": {"num_beams": 5}},
]

LENGTH_MIN, LENGTH_MAX = 0.4, 2.5


# --------------------------------------------------------------------------- #
# Lexicon
# --------------------------------------------------------------------------- #
def load_lexicon(path, categories):
    """Return (en_lower, bn) pairs for rows whose category is in `categories`,
    longest English term first (so 'pleural effusion' wins over 'effusion')."""
    lex = pd.read_csv(path)
    needed = {"english_term", "category", "bn_translation",
              "bn_transliteration", "preferred_form"}
    missing = needed - set(lex.columns)
    if missing:
        sys.exit(f"[ERROR] lexicon missing columns: {missing}")

    terms = []
    for _, r in lex.iterrows():
        if str(r["category"]).strip().lower() not in categories:
            continue
        en = str(r["english_term"]).strip()
        if not en or en == "nan":
            continue
        pref = str(r["preferred_form"]).strip().lower()
        bn = str(r["bn_transliteration"] if pref == "transliteration"
                 else r["bn_translation"]).strip()
        if not bn or bn == "nan":
            bn = str(r["bn_translation"]).strip()
        terms.append((en.lower(), nfc(bn)))
    terms.sort(key=lambda t: -len(t[0]))
    return terms


def nfc(s):
    return unicodedata.normalize("NFC", s) if isinstance(s, str) else s


# --------------------------------------------------------------------------- #
# Mask / substitute / repair
# --------------------------------------------------------------------------- #
PH = lambda i: f" __T{i}__ "
# The MT model sometimes mangles placeholders ("__T1__" -> "_ T1__", "__ T 1 __").
# Match any of those forms so a term the model kept is not counted as lost.
PH_RE = re.compile(r"_{1,2}\s*T\s*(\d+)\s*_{1,2}")


def term_pattern(en):
    """Regex for a lexicon term that also matches its plural
    (effusion -> effusions, abnormality -> abnormalities)."""
    if en.endswith("y"):
        return re.escape(en[:-1]) + r"(?:y|ies)"
    return re.escape(en) + r"(?:e?s)?"


def mask_detail(text, terms):
    """Replace clinical terms with placeholders.
    Returns (masked, {idx: bn}, {idx: en})."""
    if not isinstance(text, str) or not text.strip():
        return "", {}, {}
    masked, mapping, en_of, idx = text, {}, {}, 0
    for en, bn in terms:
        pattern = re.compile(r"\b" + term_pattern(en) + r"\b", re.IGNORECASE)
        if pattern.search(masked):
            masked = pattern.sub(PH(idx), masked)
            mapping[idx] = bn
            en_of[idx] = en
            idx += 1
    return masked, mapping, en_of


def mask(text, terms):
    """Replace clinical terms with placeholders. Returns (masked, {idx: bn})."""
    masked, mapping, _ = mask_detail(text, terms)
    return masked, mapping


def substitute(bn_text, mapping):
    """Placeholders -> Bengali terms. Repeated placeholders are dropped.
    Returns (text, n_unique_survived, n_duplicates_dropped)."""
    out, seen, dups = substitute_detail(bn_text, mapping)
    return out, len(seen), dups


def substitute_detail(bn_text, mapping):
    """Like substitute(), but returns the set of placeholder ids that survived."""
    seen, dups = set(), 0

    def repl(m):
        nonlocal dups
        i = int(m.group(1))
        if i not in mapping:
            return ""
        if i in seen:
            dups += 1
            return ""
        seen.add(i)
        return mapping[i]

    out = PH_RE.sub(repl, bn_text)
    return re.sub(r"\s+", " ", out).strip(), seen, dups


def repair(bn_text, repair_terms):
    """Replace English words the MT model left untranslated with lexicon Bengali.
    Only Latin-script matches are touched, so Bengali text is never altered."""
    out = bn_text
    for en, bn in repair_terms:
        out = re.sub(r"(?<![A-Za-z])" + term_pattern(en) + r"(?![A-Za-z])",
                     bn, out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


# --------------------------------------------------------------------------- #
# Verifier
# --------------------------------------------------------------------------- #
SRC_NEG = re.compile(r"\b(no|not|without|negative for|free of|absent|neither|nor)\b",
                     re.IGNORECASE)
BN_NEG = {nfc(w) for w in ("নেই", "না", "নয়", "নাই", "অনুপস্থিত", "ছাড়া", "মুক্ত", "নেতিবাচক")}
BN_SPLIT = re.compile(r"[\s।,.;:!?()\-]+")
BN_SENT = re.compile(r"[।.!?]+")
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")


NEG_SUFFIX = nfc("নি")   # verb negation suffix: দেখা যায়নি, হয়নি, পাওয়া যায়নি


EMPHATIC = nfc("ই")      # emphatic ending: ছাড়া -> ছাড়াই, নেই stays নেই


def is_bn_negation(tok):
    """Standalone negation word (also with emphatic -ই, e.g. ছাড়াই),
    or a verb carrying the negative suffix -নি (দেখা যায়নি)."""
    tok = nfc(tok)
    if tok in BN_NEG:
        return True
    if tok.endswith(EMPHATIC) and tok[:-len(EMPHATIC)] in BN_NEG:
        return True
    return len(tok) > 2 and tok.endswith(NEG_SUFFIX)


EN_SENT = re.compile(r"[.!?;]+")


def negated_sentences(src):
    """Number of English sentences that contain at least one negation.
    One Bengali verb can negate a whole list ("no X, no Y seen" ->
    "X, Y দেখা যায়নি"), so negation is checked per sentence, not per word."""
    return sum(1 for s in EN_SENT.split(src or "") if SRC_NEG.search(s))


def negation_added(src, bn):
    """True if the model negated a sentence that was positive in English
    ("Cholecystectomy clips are present" -> "... ক্লিপ নেই").
    Only checked when English and Bengali have the same number of sentences,
    so each pair can be compared; otherwise we cannot align them safely."""
    en_sents = [s for s in EN_SENT.split(src or "") if s.strip()]
    bn_sents = [s for s in BN_SENT.split(nfc(bn or "")) if bn_tokens(s)]
    if not en_sents or len(en_sents) != len(bn_sents):
        return False
    for e, b in zip(en_sents, bn_sents):
        if not SRC_NEG.search(e) and any(is_bn_negation(t) for t in bn_tokens(b)):
            return True
    return False


def negation_malformed(text):
    """True if a Bengali sentence starts with 'না' ("না নিউমোথোরাক্স"):
    a word-for-word rendering of "No X" that is not valid Bengali negation."""
    na = nfc("না")
    for sent in BN_SENT.split(nfc(text)):
        toks = bn_tokens(sent)
        if toks and toks[0] == na:
            return True
    return False


def bn_tokens(text):
    return [t for t in BN_SPLIT.split(nfc(text)) if t]


def latin_ratio(text):
    if not isinstance(text, str) or not text.strip():
        return 0.0
    toks = bn_tokens(text)
    if not toks:
        return 0.0
    return sum(1 for t in toks if LATIN_WORD.fullmatch(t)) / len(toks)


def negation_flip(text):
    """True if any Bengali sentence has 'না' together with 'আছে' (no ... there is)."""
    na, ache = nfc("না"), nfc("আছে")
    for sent in BN_SENT.split(nfc(text)):
        toks = bn_tokens(sent)
        if na in toks and ache in toks:
            return True
    return False


def verify(src, bn, n_expected, n_survived, n_dups, max_latin):
    """Score one translation. Returns dict with reward, ok, reasons, and details."""
    reasons = []

    lost = max(0, n_expected - n_survived)
    lost_frac = lost / n_expected if n_expected else 0.0
    if lost:
        reasons.append("lost_term")

    neg_src = negated_sentences(src)          # English sentences with a negation
    neg_bn = sum(1 for t in bn_tokens(bn) if is_bn_negation(t))
    neg_missing = max(0, neg_src - neg_bn)
    flip = negation_flip(bn)
    malformed = negation_malformed(bn)
    added = negation_added(src, bn)
    neg_frac = (neg_missing / neg_src) if neg_src else 0.0
    if flip or added:
        neg_frac = max(neg_frac, 1.0)
    if added:
        reasons.append("negation_added")
    if malformed:
        neg_frac = max(neg_frac, 0.5)
    if flip:
        reasons.append("negation_flip")
    if malformed:
        reasons.append("negation_malformed")
    if neg_missing:
        reasons.append("negation_missing")

    lat = latin_ratio(bn)
    if lat > max_latin:
        reasons.append("english_leak")

    src_words = len((src or "").split())
    bn_words = len(bn_tokens(bn))
    ratio = (bn_words / src_words) if src_words else 1.0
    length_bad = not (LENGTH_MIN <= ratio <= LENGTH_MAX)
    if length_bad:
        reasons.append("length")

    reward = (1.0 - 0.5 * lost_frac - 0.4 * neg_frac - 1.0 * lat
              - 0.2 * length_bad - 0.05 * n_dups)
    return {
        "reward": round(max(0.0, reward), 4),
        "ok": not reasons,
        "reasons": reasons,
        "lost": lost,
        "latin": round(lat, 3),
        "neg_src": neg_src,
        "neg_bn": neg_bn,
        "dups": n_dups,
    }


# --------------------------------------------------------------------------- #
# Translator
# --------------------------------------------------------------------------- #
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def build_translator(model_name, device, batch_size, max_len):
    """Return translate(texts, gen_kwargs) -> list[str]  (eng_Latn -> ben_Beng)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    print(f"[model] loading {model_name} on {device} ...")
    tok = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device).eval()
    bos = tok.convert_tokens_to_ids("ben_Beng")

    @torch.inference_mode()
    def translate(texts, gen_kwargs):
        out = [""] * len(texts)
        idx = [i for i, t in enumerate(texts) if t and t.strip()]
        todo = [texts[i] for i in idx]
        res = []
        for s in range(0, len(todo), batch_size):
            chunk = todo[s:s + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True,
                      truncation=True, max_length=max_len).to(device)
            gen = model.generate(**enc, forced_bos_token_id=bos,
                                 max_length=max_len, **gen_kwargs)
            res.extend(tok.batch_decode(gen, skip_special_tokens=True))
        for i, r in zip(idx, res):
            out[i] = r
        return out

    return translate


def run_strategy(translate, strategy, texts):
    """Translate texts with one strategy (whole text or sentence by sentence)."""
    if not strategy["split"]:
        return translate(texts, strategy["gen"])
    flat, owner = [], []
    for i, t in enumerate(texts):
        for sent in SENT_SPLIT.split(t.strip()) if t and t.strip() else []:
            if sent.strip():
                flat.append(sent.strip())
                owner.append(i)
    outs = translate(flat, strategy["gen"]) if flat else []
    joined = [[] for _ in texts]
    for i, o in zip(owner, outs):
        joined[i].append(o)
    return [" ".join(parts) for parts in joined]


# --------------------------------------------------------------------------- #
# Self-verifying loop for one field
# --------------------------------------------------------------------------- #
def translate_field(texts, uids, field, terms, repair_terms, translate,
                    strategies, max_latin, log):
    """Returns a list of result dicts, one per row."""
    n = len(texts)
    details = [mask_detail(t, terms) for t in texts]
    masked = [d[0] for d in details]
    maps = [d[1] for d in details]
    en_maps = [d[2] for d in details]
    lost_terms = [set() for _ in range(n)]   # English terms dropped in any attempt

    best = [None] * n
    pending = []
    for i, t in enumerate(texts):
        if isinstance(t, str) and t.strip():
            pending.append(i)
        else:
            best[i] = {"text": "", "reward": 1.0, "ok": True, "reasons": [],
                       "lost": 0, "latin": 0.0, "neg_src": 0, "neg_bn": 0,
                       "dups": 0, "attempts": 0, "strategy": "", "first_try_ok": True,
                       "unmasked": []}

    for k, strat in enumerate(strategies, start=1):
        if not pending:
            break

        if strat.get("unmask_lost"):
            # Only reports where a masked term kept being dropped. Re-mask
            # without those terms (and any shorter term inside them).
            rows = [i for i in pending if lost_terms[i]]
            if not rows:
                continue
            row_masked, row_maps, unmasked = [], [], []
            for i in rows:
                drop = lost_terms[i]
                keep = [t for t in terms if not any(t[0] in d for d in drop)]
                m, mp, _ = mask_detail(texts[i], keep)
                row_masked.append(m)
                row_maps.append(mp)
                unmasked.append(sorted(drop))
        else:
            rows = pending
            row_masked = [masked[i] for i in rows]
            row_maps = [maps[i] for i in rows]
            unmasked = [[] for _ in rows]

        print(f"[{field}] attempt {k} ({strat['name']}): {len(rows)} to translate")
        outs = run_strategy(translate, strat, row_masked)
        failed = set()
        for i, raw, mp, um in zip(rows, outs, row_maps, unmasked):
            txt, seen, dups = substitute_detail(nfc(raw), mp)
            if not strat.get("unmask_lost"):
                lost_terms[i] |= {en_maps[i][j] for j in set(mp) - seen}
            txt = repair(txt, repair_terms)
            v = verify(texts[i], txt, len(mp), len(seen), dups, max_latin)
            log.append({"uid": uids[i], "field": field, "attempt": k,
                        "strategy": strat["name"], "reward": v["reward"],
                        "ok": int(v["ok"]), "reasons": ";".join(v["reasons"])})
            cand = {**v, "text": txt, "strategy": strat["name"], "unmasked": um}
            if v["ok"]:
                best[i] = cand                       # reward: accept
            else:
                if best[i] is None or v["reward"] > best[i]["reward"]:
                    best[i] = cand                   # penalty: keep best so far, retry
                failed.add(i)
            best[i]["attempts"] = k
            best[i]["first_try_ok"] = (k == 1 and v["ok"])
        # rows not tried this round (unmask step skips some) stay pending
        pending = [i for i in pending if i in failed or i not in rows]

    return best


# --------------------------------------------------------------------------- #
def print_row(r, full=False):
    """Print one report: findings, and for review rows the impression too,
    since a failure can come from either field."""
    cut = None if full else 160
    print("-" * 68)
    print(f"[uid {r['uid']} | {r['bn_status']}, reward {r['bn_reward']}, "
          f"attempts {r['bn_attempts']}"
          + (f" | {r['bn_fail_reasons']}" if r["bn_fail_reasons"] else "") + "]")
    print("EN findings  :", str(r["findings"])[:cut])
    print("BN findings  :", str(r["findings_bn"])[:cut])
    if full and str(r.get("impression", "")).strip() not in ("", "nan"):
        print("EN impression:", str(r["impression"]))
        print("BN impression:", str(r["impression_bn"]))


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    default_dir = ("/kaggle/working/iu_xray_processed"
                   if os.path.isdir("/kaggle/working") else "./iu_xray_processed")
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--manifest", default=os.path.join(default_dir, "manifest.csv"))
    ap.add_argument("--lexicon", default=os.path.join(here, "lexicon", "bn_radiology_terms.csv"))
    ap.add_argument("--out", default=os.path.join(default_dir, "manifest_bn.csv"))
    ap.add_argument("--log", default=os.path.join(default_dir, "bn_attempt_log.csv"))
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--max-attempts", type=int, default=len(STRATEGIES),
                    help=f"How many strategies to try (1..{len(STRATEGIES)}).")
    ap.add_argument("--max-latin", type=float, default=0.10,
                    help="Max share of English words before a translation fails.")
    ap.add_argument("--limit", type=int, default=None, help="Smoke-test on first N rows.")
    ap.add_argument("--show-review", type=int, default=5,
                    help="How many needs_review reports to print in full.")
    ap.add_argument("--device", default=None, help="cuda / cpu (auto if unset).")
    args, _ = ap.parse_known_args()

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
    df = df.reset_index(drop=True)

    mask_terms = load_lexicon(args.lexicon, {"finding", "anatomy", "status", "phrase"})
    repair_terms = load_lexicon(args.lexicon, {"finding", "anatomy", "descriptor", "status", "phrase"})
    strategies = STRATEGIES[:max(1, min(args.max_attempts, len(STRATEGIES)))]
    print(f"[lexicon] {len(mask_terms)} terms masked, {len(repair_terms)} used for repair")
    print(f"[data] {len(df)} studies, up to {len(strategies)} attempts each")

    translate = build_translator(args.model, device, args.batch_size, args.max_len)

    log = []
    uids = df["uid"].tolist()
    res_f = translate_field(df["findings"].tolist(), uids, "findings", mask_terms,
                            repair_terms, translate, strategies, args.max_latin, log)
    if "impression" in df.columns:
        res_i = translate_field(df["impression"].tolist(), uids, "impression", mask_terms,
                                repair_terms, translate, strategies, args.max_latin, log)
    else:
        res_i = translate_field([""] * len(df), uids, "impression", mask_terms,
                                repair_terms, translate, strategies, args.max_latin, log)

    df["findings_bn"] = [r["text"] for r in res_f]
    df["impression_bn"] = [r["text"] for r in res_i]
    df["report_full_bn"] = (df["findings_bn"] + " " + df["impression_bn"]).str.strip()

    pairs = list(zip(res_f, res_i))
    df["bn_reward"] = [round(min(f["reward"], i["reward"]), 4) for f, i in pairs]
    df["bn_attempts"] = [max(f["attempts"], i["attempts"]) for f, i in pairs]
    df["bn_status"] = ["accepted" if f["ok"] and i["ok"] else "needs_review" for f, i in pairs]
    df["bn_fail_reasons"] = [";".join(sorted(set(f["reasons"]) | set(i["reasons"])))
                             for f, i in pairs]
    df["bn_lost_terms"] = [f["lost"] + i["lost"] for f, i in pairs]
    df["bn_neg_src"] = [f["neg_src"] + i["neg_src"] for f, i in pairs]
    df["bn_neg_bn"] = [f["neg_bn"] + i["neg_bn"] for f, i in pairs]
    df["bn_latin_ratio"] = df["report_full_bn"].map(latin_ratio).round(3)
    df["bn_unmasked_terms"] = [";".join(sorted(set(f.get("unmasked", [])) | set(i.get("unmasked", []))))
                               for f, i in pairs]
    df["bn_qa_ok"] = (df["bn_status"] == "accepted").astype(int)
    first_ok = [int(f["first_try_ok"] and i["first_try_ok"]) for f, i in pairs]

    df.to_csv(args.out, index=False)
    pd.DataFrame(log).to_csv(args.log, index=False)

    # ------------------------------------------------------------------ #
    n = len(df)
    n_first = sum(first_ok)
    n_final = int(df["bn_qa_ok"].sum())
    attempts_hist = Counter(df.loc[df.bn_status == "accepted", "bn_attempts"])
    review = df[df.bn_status == "needs_review"]
    reason_counts = Counter(r for rs in review["bn_fail_reasons"] for r in rs.split(";") if r)

    print("\n" + "=" * 68)
    print("BENGALI CORPUS BUILT  (self-verifying)")
    print("=" * 68)
    print(f"studies                      : {n}")
    print(f"passed on first attempt      : {n_first}  ({100*n_first/n:.1f}%)")
    print(f"passed after retries         : {n_final}  ({100*n_final/n:.1f}%)")
    print(f"needs review (all failed)    : {len(review)}  ({100*len(review)/n:.1f}%)")
    n_unm = int(((df.bn_status == "accepted") & (df.bn_unmasked_terms != "")).sum())
    print(f"  of which a term was unmasked: {n_unm}  (check these first)")
    print(f"mean reward                  : {df['bn_reward'].mean():.3f}")
    print("accepted at attempt          : "
          + ", ".join(f"#{k}: {attempts_hist[k]}" for k in sorted(attempts_hist)))
    if reason_counts:
        print("why reviews failed           : "
              + ", ".join(f"{r} {c}" for r, c in reason_counts.most_common()))
    print(f"output                       : {args.out}")
    print(f"attempt log                  : {args.log}")
    print("-" * 68)

    print("\nSAMPLES (first accepted):")
    accepted = df[df.bn_status == "accepted"]
    for idx in list(accepted.index[:1]):
        print_row(df.loc[idx])

    if len(review):
        print(f"\nNEEDS REVIEW (first {min(args.show_review, len(review))} of {len(review)}):")
        for idx in list(review.index[:args.show_review]):
            print_row(df.loc[idx], full=True)
    print("=" * 68)
    print("\nThe verifier only catches what it checks. Have a clinician review a")
    print("stratified sample, including some 'accepted' reports, before training.\n")


if __name__ == "__main__":
    main()
