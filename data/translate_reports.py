#!/usr/bin/env python3
"""
translate_reports.py
====================
English -> Bengali radiology report translation for BanglaRAD.

Reports are translated SENTENCE BY SENTENCE:

  1. translation memory : a sentence found in the verified translation memory
                          (lexicon/translation_memory.csv) is used directly,
                          no model involved.
  2. rewrite            : a verb-less sentence is rewritten into the form the
                          model handles well ("No pneumothorax." ->
                          "There is no pneumothorax."). Meaning is unchanged.
  3. cache              : identical sentences are translated once.
  4. self-verifying loop, per sentence:

         mask -> translate (strategy k) -> substitute -> repair -> VERIFY
                      ^                                             |
                      |          fail (penalty): try k+1            |
                      +---------------------------------------------+
         pass (reward)         -> accept
         all strategies failed -> keep best attempt, flag for review

  5. reassemble         : sentences are joined back into the report; the
                          report's status is its worst sentence's status.

Pipeline steps inside the loop
------------------------------
mask       : clinical terms and phrases (finding/anatomy/status/phrase rows of
             the lexicon) become placeholders so the model cannot mistranslate
             them. Plurals are matched too.
translate  : NLLB-200, eng_Latn -> ben_Beng.
substitute : placeholders -> verified Bengali (damaged or repeated ones handled).
repair     : English words the model left untranslated that match a lexicon
             term are replaced with their Bengali form. Negation is never
             touched: Bengali puts it at the end of the clause and MT does that.

Verifier (any failure triggers a retry)
---------------------------------------
lost_term          a masked clinical term did not come back (finding dropped)
negation_missing   a negated English sentence has no Bengali negation
negation_added     a positive English sentence gained a Bengali negation
negation_flip      "না ... আছে" ("no ... there is")
negation_malformed sentence starts with "না" ("না নিউমোথোরাক্স")
english_leak       share of English words > --max-latin
length             Bengali/English word ratio outside [0.4, 2.5] (sentences
                   of 4+ words only; catches cut-off or looping output)
number_mismatch    a number in the English is missing from the Bengali
                   (Bengali digits accepted); "4.5 cm" -> "4. 5" fails
without_inverted   "A without B" came out as "B without A": in the raw output
                   the term just before ছাড়া is not one the English negated
                   ("lungs clear without infiltrate" -> "infiltrate clear
                   without lungs")
laterality_missing the English says right/left but the Bengali has no ডান/বাম
                   ("right mid lung nodule" -> "exactly in the middle")
imperative         Bengali command form (করুন, দেখুন ...) where the English
                   gives no recommendation: "Clear lungs" -> "clean the lungs"
roundtrip_low      (only with --roundtrip gate) back-translation chrF below
                   --roundtrip-min. NOT recommended as a gate: calibrated on
                   260 hand-judged sentences, no threshold separated errors
                   from good translations (best precision 0.5 at 15% recall).
                   Default 'report' keeps the back-translation as a review aid.

Reward (ranks attempts; 1.0 = perfect)
    1 - 0.5*lost_frac - 0.4*negation_frac - 1.0*latin_ratio
      - 0.2*length_bad - 0.05*duplicates_dropped

Last-resort attempt
-------------------
If a masked term keeps getting dropped, its Bengali form is written directly
into the English sentence before translating, and the output must contain
that Bengali form. If the model drops it again, the sentence fails. (An
earlier version let the model translate the term freely; it then dropped
the finding silently, e.g. "no airspace opacities to suggest pneumonia" ->
"no reason to be infected with pneumonia".)

Report status
-------------
accepted      every sentence passed (from memory or the loop)
needs_review  at least one sentence failed every attempt
Extra columns flag reports to look at first: bn_inline_terms (last-resort
attempt used), bn_redacted_sentences (sentence damaged by de-identification,
e.g. "The are intact."), bn_english_words (English left in the output).

What this is and is not
-----------------------
Verify-and-retry (best-of-N with a verifier) plus a translation memory. The
model's weights are NOT updated; the reward only chooses between attempts.
The verifier catches what it checks for and nothing else: a fluent but wrong
translation of a word outside the lexicon will pass. A clinician still needs
to review a stratified sample, and to verify the translation memory.

Usage (Kaggle GPU)
------------------
    pip install -q transformers sentencepiece
    python translate_reports.py --limit 50     # smoke test
    python translate_reports.py                # full corpus

Outputs
-------
manifest_bn.csv       manifest + Bengali text + per-report QA columns
bn_attempt_log.csv    every attempt per unique sentence, with reward and reasons
"""

import argparse
import os
import re
import sys
import unicodedata
from collections import Counter

import pandas as pd


# --------------------------------------------------------------------------- #
# Retry strategies, tried in order, per sentence. Only failing sentences retry.
# --------------------------------------------------------------------------- #
STRATEGIES = [
    {"name": "beam4", "gen": {"num_beams": 4}},
    {"name": "beam8_norepeat",
     "gen": {"num_beams": 8, "no_repeat_ngram_size": 3, "repetition_penalty": 1.2}},
    {"name": "beam12_norepeat",
     "gen": {"num_beams": 12, "no_repeat_ngram_size": 3, "length_penalty": 1.2}},
    # Last resort, only for sentences where a masked term kept getting dropped:
    # write the term's Bengali form into the English sentence and require it
    # to appear in the output. Recorded in bn_inline_terms.
    {"name": "beam5_inline_lost", "inline_lost": True, "gen": {"num_beams": 5}},
]

# Lexicon categories that are masked before translation. 'modifier' holds
# adjectives the model gets the wrong sense of (anterior -> "previous",
# lateral -> "neighbouring"); masking them is safe because a dropped term is
# retried and finally inlined with its presence verified.
MASK_CATEGORIES = {"finding", "anatomy", "status", "phrase", "modifier"}
REPAIR_CATEGORIES = MASK_CATEGORIES | {"descriptor"}

LENGTH_MIN, LENGTH_MAX = 0.4, 2.5
LENGTH_MIN_WORDS = 4      # length check only for sentences this long
REDACT = "⟦R⟧"            # inserted by prepare_iu_xray.py where XXXX was removed
REDACTED_MIN_WORDS = 3   # shorter sentences that lost words to de-identification are dropped


def nfc(s):
    return unicodedata.normalize("NFC", s) if isinstance(s, str) else s


# --------------------------------------------------------------------------- #
# Lexicon and translation memory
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


def norm_sentence(s):
    """Normalized key for matching sentences: lowercase, single spaces,
    no space before punctuation, no trailing punctuation."""
    s = str(s or "").lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    s = re.sub(r"[.!?;,\s]+$", "", s.strip())
    return s.strip()


def load_tm(path):
    """Translation memory: {normalized English sentence: verified Bengali}."""
    if not path or not os.path.isfile(path):
        return {}
    tm = pd.read_csv(path)
    out = {}
    for _, r in tm.iterrows():
        en, bn = str(r.get("en_sentence", "")), str(r.get("bn_sentence", ""))
        if en.strip() and bn.strip() and bn != "nan":
            out[norm_sentence(en)] = nfc(bn.strip())
    return out


# --------------------------------------------------------------------------- #
# Sentences
# --------------------------------------------------------------------------- #
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
VERB = re.compile(r"\b(is|are|was|were|be|been|seen|identified|noted|present|"
                  r"demonstrated|evident|appreciated|shown|has|have)\b",
                  re.IGNORECASE)
VERBLESS_NEG = re.compile(r"^\s*(no|negative for|negative)\s+(.+)$", re.IGNORECASE)


def split_sentences(text):
    if not isinstance(text, str) or not text.strip():
        return []
    return [s.strip() for s in SENT_SPLIT.split(text.strip()) if s.strip()]


LIST_MARKER = re.compile(r"^\(?(\d{1,2})[.)]$")
BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def list_marker(s):
    """'1.' -> '১.' ; returns None if s is not a bare list number."""
    m = LIST_MARKER.match(s.strip())
    return (m.group(1).translate(BN_DIGITS) + ".") if m else None


def rewrite_verbless(s):
    """'No pneumothorax.' -> 'There is no pneumothorax.'
    'Negative for X.' / 'Negative acute X.' -> 'There is no ...'
    The model drops the negation on verb-less fragments but handles
    'There is no X.' reliably. Sentences with a verb are left alone."""
    if VERB.search(s):
        return s
    m = VERBLESS_NEG.match(s)
    if m:
        return "There is no " + m.group(2)
    return s


# --------------------------------------------------------------------------- #
# Mask / substitute / repair
# --------------------------------------------------------------------------- #
PH = lambda i: f" __T{i}__ "
# The MT model sometimes damages placeholders ("__T1__" -> "_ T1__", "__ T 1 __").
# Match any of those forms so a term the model kept is not counted as lost.
# The 1.3B model sometimes transliterates it into Bengali script ("__টি১__").
PH_RE = re.compile(r"_{1,2}\s*(?:T|টি)\s*([0-9০-৯]+)\s*_{1,2}")


def ph_id(s):
    """Placeholder number as int, Bengali digits allowed."""
    return int(s.translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")))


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

        def one(m, en=en, bn=bn):
            # Every occurrence gets its own placeholder. With a shared one,
            # "left pleural effusion and right pleural effusion" lost the
            # second effusion as a "duplicate" (uid 25).
            nonlocal idx
            mapping[idx] = bn
            en_of[idx] = en
            idx += 1
            return PH(idx - 1)

        masked = pattern.sub(one, masked)
    return masked, mapping, en_of


def mask(text, terms):
    """Replace clinical terms with placeholders. Returns (masked, {idx: bn})."""
    masked, mapping, _ = mask_detail(text, terms)
    return masked, mapping


def substitute_detail(bn_text, mapping):
    """Placeholders -> Bengali terms; repeated placeholders are dropped.
    Returns (text, set_of_surviving_ids, n_duplicates_dropped)."""
    seen, dups = set(), 0

    def repl(m):
        nonlocal dups
        i = ph_id(m.group(1))
        if i not in mapping:
            return ""
        if i in seen:
            dups += 1
            return ""
        seen.add(i)
        return mapping[i]

    out = PH_RE.sub(repl, bn_text)
    return re.sub(r"\s+", " ", out).strip(), seen, dups


def substitute(bn_text, mapping):
    """Returns (text, n_unique_survived, n_duplicates_dropped)."""
    out, seen, dups = substitute_detail(bn_text, mapping)
    return out, len(seen), dups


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
SRC_NEG = re.compile(r"\b(no|not|without|negative|free of|clear of|absent|neither|nor)\b",
                     re.IGNORECASE)
# "নি" alone: older spelling writes the verb suffix apart ("চিহ্নিত করা হয় নি").
BN_NEG = {nfc(w) for w in ("নেই", "না", "নয়", "নাই", "নি", "অনুপস্থিত", "ছাড়া", "মুক্ত", "নেতিবাচক")}
FREE = nfc("মুক্ত")
EN_FREE_OF = re.compile(r"\b(free|clear) of\b", re.IGNORECASE)
BN_SPLIT = re.compile(r"[\s।,.;:!?()\-]+")
BN_SENT = re.compile(r"[।.!?]+")
EN_SENT = re.compile(r"[.!?;]+")
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
NEG_SUFFIX = nfc("নি")   # verb negation suffix: দেখা যায়নি, হয়নি, পাওয়া যায়নি
EMPHATICS = (nfc("ই"), nfc("ও"))   # emphatic endings: ছাড়া -> ছাড়াই, না -> নাও


def bn_tokens(text):
    return [t for t in BN_SPLIT.split(nfc(text or "")) if t]


def is_bn_negation(tok):
    """Standalone negation word (also with emphatic -ই, e.g. ছাড়াই),
    or a verb carrying the negative suffix -নি (দেখা যায়নি)."""
    tok = nfc(tok)
    if tok in BN_NEG:
        return True
    for e in EMPHATICS:
        if tok.endswith(e) and tok[:-len(e)] in BN_NEG:
            return True
    return len(tok) > 2 and tok.endswith(NEG_SUFFIX)


def bn_negations(bn, src):
    """Negation tokens in the Bengali. মুক্ত ('free') counts only when the
    English says 'free of' / 'clear of'; in 'free air' it is not a negation."""
    allow_free = bool(EN_FREE_OF.search(src or ""))
    return [t for t in bn_tokens(bn) if is_bn_negation(t) and (allow_free or nfc(t) != FREE)]


def negated_sentences(src):
    """Number of English sentences that contain at least one negation.
    One Bengali verb can negate a whole list ("no X, no Y seen" ->
    "X, Y দেখা যায়নি"), so negation is checked per sentence, not per word."""
    return sum(1 for s in EN_SENT.split(src or "") if SRC_NEG.search(s))


def negation_added(src, bn):
    """True if the model negated a sentence that was positive in English
    ("Cholecystectomy clips are present" -> "... ক্লিপ নেই").
    Only checked when English and Bengali have the same number of sentences."""
    en_sents = [s for s in EN_SENT.split(src or "") if s.strip()]
    bn_sents = [s for s in BN_SENT.split(nfc(bn or "")) if bn_tokens(s)]
    if not en_sents or len(en_sents) != len(bn_sents):
        return False
    for e, b in zip(en_sents, bn_sents):
        if not SRC_NEG.search(e) and bn_negations(b, e):
            return True
    return False


def negation_malformed(text):
    """True if a Bengali sentence starts with 'না' ("না নিউমোথোরাক্স")."""
    na = nfc("না")
    for sent in BN_SENT.split(nfc(text or "")):
        toks = bn_tokens(sent)
        if toks and toks[0] == na:
            return True
    return False


def negation_flip(text):
    """True if a Bengali sentence has 'না' together with 'আছে' (no ... there is)."""
    na, ache = nfc("না"), nfc("আছে")
    for sent in BN_SENT.split(nfc(text or "")):
        toks = bn_tokens(sent)
        if na in toks and ache in toks:
            return True
    return False


# Leak policy, set from --leak-policy:
#   strict  : any English word left in the output counts as leakage
#   codemix : only English function words count ("of the", "noted"); English
#             medical terms are allowed, as Bangladeshi clinicians often write
#             them that way. They are still listed in bn_english_words.
LEAK_POLICY = "strict"
FUNCTION_WORDS = {"of", "the", "and", "or", "with", "in", "on", "at", "to", "for",
                  "from", "by", "is", "are", "was", "were", "be", "noted", "seen",
                  "a", "an", "as", "which", "that", "this", "there", "than",
                  "into", "within", "has", "have", "not", "no"}


def leaked_words(text):
    """English words left in Bengali output. Uppercase abbreviations (CABG,
    CT, COPD, PA) are kept in English in Bengali clinical writing, so they
    are not counted."""
    return [t for t in bn_tokens(text) if LATIN_WORD.fullmatch(t) and not t.isupper()]


def latin_ratio(text):
    if not isinstance(text, str) or not text.strip():
        return 0.0
    toks = bn_tokens(text)
    if not toks:
        return 0.0
    leaked = leaked_words(text)
    if LEAK_POLICY == "codemix":
        leaked = [w for w in leaked if w.lower() in FUNCTION_WORDS]
    return len(leaked) / len(toks)


BN_DIGITS_TO_ASCII = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
BN_IMPERATIVE = {nfc(w) for w in ("করুন", "দেখুন", "নিন", "দিন", "রাখুন", "বলুন", "করো")}
EN_ADVICE = re.compile(r"\b(recommend|recommended|recommendation|please|consider|"
                       r"suggest|suggested|correlat\w*|advise\w*|follow-?up)\b", re.IGNORECASE)


WITHOUT_EN = re.compile(r"\bwithout\b", re.IGNORECASE)
BN_WITHOUT = {nfc("ছাড়া"), nfc("ছাড়াই")}
TOKEN_OR_PH = re.compile(r"_{1,2}\s*(?:T|টি)\s*[0-9০-৯]+\s*_{1,2}|[^\s।,.;:!?()]+")


def without_inverted(masked_src, raw_bn):
    """True if 'A without B' came out as 'B without A'.

    Uses placeholders: the English terms after 'without' (to the end of the
    clause) are the ones that must be negated. In the raw Bengali, the
    placeholder immediately before ছাড়া must be one of them. If the token
    before ছাড়া is not a placeholder, nothing is checked."""
    want = set()
    for m in WITHOUT_EN.finditer(masked_src or ""):
        clause = re.split(r"[.;]", masked_src[m.end():], maxsplit=1)[0]
        want |= {ph_id(x) for x in PH_RE.findall(clause)}
    if not want:
        return False
    toks = TOKEN_OR_PH.findall(nfc(raw_bn or ""))
    for j, t in enumerate(toks):
        if nfc(t) in BN_WITHOUT and j > 0:
            m = PH_RE.fullmatch(toks[j - 1].strip())
            if m and ph_id(m.group(1)) not in want:
                return True
    return False


BN_ORDINAL_WORDS = {1: "প্রথম", 2: "দ্বিতীয়", 3: "তৃতীয়", 4: "চতুর্থ", 5: "পঞ্চম",
                    6: "ষষ্ঠ", 7: "সপ্তম", 8: "অষ্টম", 9: "নবম", 10: "দশম",
                    11: "একাদশ", 12: "দ্বাদশ"}


def missing_numbers(src, bn):
    """Numbers in the English that do not appear in the Bengali.
    Bengali digits are converted first, so '৪.৫' matches '4.5'; an ordinal
    may also be written as a Bengali word ('10th' -> 'দশম')."""
    want = Counter(NUMBER.findall(src or ""))
    have = Counter(NUMBER.findall((bn or "").translate(BN_DIGITS_TO_ASCII)))
    missing = want - have
    bnn = nfc(bn or "")
    for n in list(missing):
        word = BN_ORDINAL_WORDS.get(int(float(n))) if "." not in n else None
        if word and nfc(word) in bnn:
            del missing[n]
    return sorted(missing.elements())


EN_SIDE = re.compile(r"\b(right|left)\b", re.IGNORECASE)
BN_RIGHT = (nfc("ডান"),)
BN_LEFT = (nfc("বাম"), nfc("বাঁ"))


def laterality_missing(src, bn):
    """True if a side named in the English is absent from the Bengali.
    The model reads 'right' as 'correct' (ঠিক) and the side is lost."""
    sides = {m.lower() for m in EN_SIDE.findall(src or "")}
    toks = bn_tokens(bn)
    has_right = any(t.startswith(BN_RIGHT) for t in toks)
    has_left = any(t.startswith(BN_LEFT) for t in toks)
    return ("right" in sides and not has_right) or ("left" in sides and not has_left)


def imperative_error(src, bn):
    """A Bengali command form ('করুন') where the English gives no advice.
    'Clear lungs bilaterally' -> 'ফুসফুস পরিষ্কার করুন' ('clean the lungs')."""
    if EN_ADVICE.search(src or ""):
        return False
    return any(t in BN_IMPERATIVE for t in bn_tokens(bn))


def verify(src, bn, n_expected, n_survived, n_dups, max_latin):
    """Score one translation. Returns dict with reward, ok, reasons, and details."""
    reasons = []

    lost = max(0, n_expected - n_survived)
    lost_frac = lost / n_expected if n_expected else 0.0
    if lost:
        reasons.append("lost_term")

    neg_src = negated_sentences(src)
    neg_bn = len(bn_negations(bn, src))
    neg_missing = max(0, neg_src - neg_bn)
    flip = negation_flip(bn)
    malformed = negation_malformed(bn)
    added = negation_added(src, bn)
    neg_frac = (neg_missing / neg_src) if neg_src else 0.0
    if flip or added:
        neg_frac = max(neg_frac, 1.0)
    if malformed:
        neg_frac = max(neg_frac, 0.5)
    if added:
        reasons.append("negation_added")
    if flip:
        reasons.append("negation_flip")
    if malformed:
        reasons.append("negation_malformed")
    if neg_missing:
        reasons.append("negation_missing")

    lat = latin_ratio(bn)
    if lat > max_latin:
        reasons.append("english_leak")

    missing_num = missing_numbers(src, bn)
    if missing_num:
        reasons.append("number_mismatch")
    imperative = imperative_error(src, bn)
    if imperative:
        reasons.append("imperative")
    side_lost = laterality_missing(src, bn)
    if side_lost:
        reasons.append("laterality_missing")

    repeated = repetition_error(src, bn)
    if repeated:
        reasons.append("repetition")

    src_words = len((src or "").split())
    bn_words = len(bn_tokens(bn))
    length_bad = False
    if src_words >= LENGTH_MIN_WORDS:
        ratio = bn_words / src_words
        length_bad = not (LENGTH_MIN <= ratio <= LENGTH_MAX)
    if length_bad:
        reasons.append("length")

    reward = (1.0 - 0.5 * lost_frac - 0.4 * neg_frac - 1.0 * lat
              - 0.2 * length_bad - 0.05 * n_dups
              - 0.3 * bool(missing_num) - 0.3 * imperative - 0.4 * side_lost
              - 0.5 * repeated)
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


def repetition_error(src, bn):
    """Degenerate decoding: the same word three times in a row, or one word
    making up a quarter or more of the sentence (at least 4 times), when the
    English doesn't repeat that much itself."""
    toks = bn_tokens(bn)
    if len(toks) < 3:
        return False
    run = 1
    for a, b in zip(toks, toks[1:]):
        run = run + 1 if a == b else 1
        if run >= 3:
            return True
    top = Counter(toks).most_common(1)[0][1]
    en = Counter(w.lower() for w in re.findall(r"[A-Za-z]+", src or ""))
    en_top = en.most_common(1)[0][1] if en else 0
    return top >= 4 and top / len(toks) >= 0.25 and top > en_top + 1


def chrf(hyp, ref, max_n=6, beta=2.0):
    """Character n-gram F-score (chrF, Popovic 2015), 0..1. Used to compare a
    back-translation with the English source; tolerant of small wording
    changes, sensitive to dropped or replaced content words."""
    hyp = re.sub(r"\s+", "", (hyp or "").lower())
    ref = re.sub(r"\s+", "", (ref or "").lower())
    precs, recs = [], []
    for n in range(1, max_n + 1):
        h = Counter(hyp[i:i + n] for i in range(len(hyp) - n + 1))
        r = Counter(ref[i:i + n] for i in range(len(ref) - n + 1))
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        precs.append(overlap / sum(h.values()))
        recs.append(overlap / sum(r.values()))
    if not precs:
        return 0.0
    p, r = sum(precs) / len(precs), sum(recs) / len(recs)
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return round((1 + b2) * p * r / (b2 * p + r), 4)


# --------------------------------------------------------------------------- #
# Translator
# --------------------------------------------------------------------------- #
def build_translator(model_name, device, batch_size, max_len, fp16=False):
    """Return (translate, back_translate):
    translate(texts, gen_kwargs) -> list[str]   eng_Latn -> ben_Beng
    back_translate(texts)        -> list[str]   ben_Beng -> eng_Latn
    Both share one loaded model."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    print(f"[model] loading {model_name} on {device} ...")
    tok = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
    tok_bn = AutoTokenizer.from_pretrained(model_name, src_lang="ben_Beng")
    dtype = torch.float16 if (fp16 and device == "cuda") else None
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    bos = tok.convert_tokens_to_ids("ben_Beng")
    bos_en = tok.convert_tokens_to_ids("eng_Latn")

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

    @torch.inference_mode()
    def back_translate(texts):
        out = [""] * len(texts)
        idx = [i for i, t in enumerate(texts) if t and t.strip()]
        todo = [texts[i] for i in idx]
        res = []
        for s in range(0, len(todo), batch_size):
            chunk = todo[s:s + batch_size]
            enc = tok_bn(chunk, return_tensors="pt", padding=True,
                         truncation=True, max_length=max_len).to(device)
            gen = model.generate(**enc, forced_bos_token_id=bos_en,
                                 max_length=max_len, num_beams=4)
            res.extend(tok_bn.batch_decode(gen, skip_special_tokens=True))
        for i, r in zip(idx, res):
            out[i] = r
        return out

    return translate, back_translate


# --------------------------------------------------------------------------- #
# Self-verifying loop over unique sentences
# --------------------------------------------------------------------------- #
def translate_sentences(sents, field, terms, repair_terms, translate,
                        strategies, max_latin, log, rt=None):
    """Run the check-and-retry loop on a list of sentences.
    rt: optional round-trip config {"fn": back_translate, "mode": "report"|"gate",
        "min": float}. Returns one result dict per sentence."""
    rt = rt or {"mode": "off"}
    n = len(sents)
    details = [mask_detail(s, terms) for s in sents]
    masked = [d[0] for d in details]
    maps = [d[1] for d in details]
    en_maps = [d[2] for d in details]
    lost_terms = [set() for _ in range(n)]   # English terms dropped in any attempt
    term_bn = dict(terms)

    best = [None] * n
    pending = list(range(n))

    for k, strat in enumerate(strategies, start=1):
        if not pending:
            break

        if strat.get("inline_lost"):
            rows = [i for i in pending if lost_terms[i]]
            if not rows:
                continue
            row_masked, row_maps, inline, row_expect = [], [], [], []
            for i in rows:
                drop = lost_terms[i]
                keep = [t for t in terms if not any(t[0] in d for d in drop)]
                m, mp, _ = mask_detail(sents[i], keep)
                expect = Counter()     # Bengali term -> times it must appear
                for en in sorted(drop, key=len, reverse=True):
                    pat = re.compile(r"\b" + term_pattern(en) + r"\b", re.IGNORECASE)
                    n_occ = len(pat.findall(m))
                    if n_occ:
                        m = pat.sub(f" {term_bn[en]} ", m)
                        expect[term_bn[en]] += n_occ
                row_masked.append(m)
                row_maps.append(mp)
                inline.append(sorted(drop))
                row_expect.append(expect)
        else:
            rows = pending
            row_masked = [masked[i] for i in rows]
            row_maps = [maps[i] for i in rows]
            inline = [[] for _ in rows]
            row_expect = [Counter() for _ in rows]

        print(f"[{field}] attempt {k} ({strat['name']}): {len(rows)} sentences")
        outs = translate(row_masked, strat["gen"])
        # pass 1: substitute, repair, rule-based checks
        checked = []
        for i, raw, mp, il, expect, msrc in zip(rows, outs, row_maps, inline,
                                                row_expect, row_masked):
            txt, seen, dups = substitute_detail(nfc(raw), mp)
            if not strat.get("inline_lost"):
                lost_terms[i] |= {en_maps[i][j] for j in set(mp) - seen}
            txt = repair(txt, repair_terms)
            # inline terms count as expected terms: each must be in the output
            n_exp = len(mp) + sum(expect.values())
            n_surv = len(seen) + sum(min(txt.count(bn), c) for bn, c in expect.items())
            v = verify(sents[i], txt, n_exp, n_surv, dups, max_latin)
            if without_inverted(msrc, raw):
                v["reasons"] = v["reasons"] + ["without_inverted"]
                v["ok"] = False
                v["reward"] = round(max(0.0, v["reward"] - 0.4), 4)
            v["roundtrip"], v["back"] = None, ""
            checked.append((i, txt, il, v))

        # pass 2: round-trip, only for translations that passed the rules
        if rt["mode"] != "off":
            passing = [(n, c) for n, c in enumerate(checked) if c[3]["ok"]]
            backs = rt["fn"]([c[1] for _, c in passing]) if passing else []
            for (n, (i, txt, il, v)), back in zip(passing, backs):
                v["back"] = back
                v["roundtrip"] = chrf(back, sents[i])
                if rt["mode"] == "gate" and v["roundtrip"] < rt["min"]:
                    v["ok"] = False
                    v["reasons"] = v["reasons"] + ["roundtrip_low"]
                    v["reward"] = round(max(0.0, v["reward"] - 0.3), 4)

        failed = set()
        for i, txt, il, v in checked:
            log.append({"field": field, "sentence": sents[i], "attempt": k,
                        "strategy": strat["name"], "reward": v["reward"],
                        "ok": int(v["ok"]), "reasons": ";".join(v["reasons"]),
                        "bn": txt, "back": v["back"], "roundtrip": v["roundtrip"]})
            cand = {**v, "text": txt, "strategy": strat["name"], "inline": il,
                    "tm": False}
            if v["ok"]:
                best[i] = cand                       # reward: accept
            else:
                if best[i] is None or v["reward"] > best[i]["reward"]:
                    best[i] = cand                   # penalty: keep best so far
                failed.add(i)
            best[i]["attempts"] = k
            best[i]["first_try_ok"] = (k == 1 and v["ok"])
        pending = [i for i in pending if i in failed or i not in rows]

    return best


def _empty_result():
    return {"text": "", "reward": 1.0, "ok": True, "reasons": [], "lost": 0,
            "latin": 0.0, "neg_src": 0, "neg_bn": 0, "dups": 0, "attempts": 0,
            "strategy": "", "first_try_ok": True, "inline": [], "tm": False,
            "tm_hits": 0, "rule_hits": 0, "redacted": 0, "n_sents": 0,
            "roundtrip_min": None}


def load_reuse(path):
    """A previous run's <out>_sentences.csv -> {cache key: row}, keeping only
    sentences that passed every check and have no English left. Used by
    --reuse so a re-run (e.g. after lexicon changes) re-translates only the
    sentences that still need work."""
    if not path:
        return {}
    if not os.path.isfile(path):
        sys.exit(f"[ERROR] --reuse file not found: {path}")
    s = pd.read_csv(path, dtype=str, keep_default_na=False)   # keys like "" or "null" stay text
    return {r["sentence"]: r for r in s.to_dict("records")
            if r.get("ok") == "1" and r.get("bn", "").strip() and not leaked_words(r["bn"])}


def reused_result(src, prev, max_latin, terms=None):
    """Re-check a previously accepted translation with the current verifier
    and lexicon. Returns a result dict like translate_sentences, or None to
    re-translate (a check now fails, or a lexicon term in the English is
    missing from the Bengali -- e.g. a term added since the earlier run)."""
    bn = nfc(prev["bn"])
    if terms:
        _, found, _ = mask_detail(src, terms)
        if any(nfc(b) not in bn for b in found.values()):
            return None
    v = verify(src, bn, 0, 0, 0, max_latin)
    if not v["ok"]:
        return None
    att = int(prev["attempts"]) if str(prev.get("attempts", "")).isdigit() else 1
    try:
        rt_score = float(prev.get("chrf", ""))
    except ValueError:
        rt_score = None
    inline = [t for t in str(prev.get("inline", "")).split(";") if t]
    return {**v, "text": bn, "strategy": "reused", "inline": inline, "tm": False,
            "attempts": att, "first_try_ok": att == 1, "roundtrip": rt_score,
            "back": prev.get("back", ""), "reused": True}


def segment_text(text, tm=None):
    """Split one report field into the units the pipeline translates.

    Returns a list of dicts, one per kept sentence:
      kind         "rule" (list number), "tm" (translation memory) or "mt" (model)
      value        Bengali for rule/tm; the cache key for mt
      english      the source sentence (redaction marker removed)
      shown        the source sentence with XXXX where words were removed
      model_input  what the model is given (after the verb-less rewrite), mt only
      redacted     1 if de-identification removed words from this sentence
    Shared by translate_field and the gold-set tools so both split identically."""
    tm = tm or {}
    out = []
    for s in split_sentences(text):
        red, shown = 0, re.sub(r"\s+", " ", s.replace(REDACT, "XXXX")).strip()
        if REDACT in s:
            # words were removed by de-identification; flag, then translate
            s = re.sub(r"\s+", " ", s.replace(REDACT, " ")).strip()
            red = 1
        if not re.search(r"[A-Za-z0-9]", s):
            continue                    # punctuation only ("." left by de-identification)
        if red and sum(bool(re.search(r"[A-Za-z0-9]", w)) for w in s.split()) < REDACTED_MIN_WORDS:
            continue                    # fragment: "at", "by dr", "No" -- nothing left to translate
        d = {"english": s, "shown": shown, "redacted": red, "model_input": ""}
        marker = list_marker(s)
        if marker:
            d.update(kind="rule", value=marker)
        elif norm_sentence(s) in tm:
            d.update(kind="tm", value=tm[norm_sentence(s)])
        else:
            rw = rewrite_verbless(s)
            d.update(kind="mt", value=norm_sentence(rw), model_input=rw)
        out.append(d)
    return out


def translate_field(texts, uids, field, terms, repair_terms, translate,
                    strategies, max_latin, log, tm=None, cache=None, rt=None,
                    reuse=None):
    """Translate one report field for every row, sentence by sentence.
    Returns one aggregated result dict per row."""
    tm = tm or {}
    cache = {} if cache is None else cache

    # 1. split, look up memory, rewrite, queue unique sentences for the model
    row_segments = []          # per row: list of ("tm", bn) or ("mt", cache_key)
    queue = {}                 # cache_key -> sentence text to translate
    row_redacted = []
    for t in texts:
        full = segment_text(t, tm)
        segs = [(d["kind"], d["value"]) for d in full]
        for d in full:
            if d["kind"] == "mt" and d["value"] not in cache and d["value"] not in queue:
                queue[d["value"]] = d["model_input"]
        row_segments.append(segs)
        row_redacted.append(sum(d["redacted"] for d in full))

    # 1b. keep previously accepted translations that still pass the checks
    if reuse:
        n_kept = 0
        for k in list(queue):
            if k in reuse:
                r = reused_result(queue[k], reuse[k], max_latin, terms)
                if r:
                    cache[k] = r
                    del queue[k]
                    n_kept += 1
        print(f"[{field}] reused {n_kept} accepted sentences from the previous run; "
              f"{len(queue)} to translate")

    # 2. self-verifying loop, once per unique sentence
    if queue:
        keys = list(queue)
        results = translate_sentences([queue[k] for k in keys], field, terms,
                                      repair_terms, translate, strategies,
                                      max_latin, log, rt=rt)
        for k, r in zip(keys, results):
            cache[k] = r

    # 3. reassemble each row
    out = []
    for segs, n_red in zip(row_segments, row_redacted):
        if not segs:
            out.append(_empty_result())
            continue
        parts, seg_results, tm_hits, rule_hits = [], [], 0, 0
        for kind, val in segs:
            if kind == "rule":
                parts.append(val)
                rule_hits += 1
            elif kind == "tm":
                parts.append(val)
                tm_hits += 1
            else:
                r = cache[val]
                parts.append(r["text"])
                seg_results.append(r)
        text = " ".join(p for p in parts if p).strip()
        reasons = sorted({x for r in seg_results for x in r["reasons"]})
        out.append({
            "text": text,
            "reward": min([r["reward"] for r in seg_results], default=1.0),
            "ok": all(r["ok"] for r in seg_results),
            "reasons": reasons,
            "lost": sum(r["lost"] for r in seg_results),
            "latin": round(latin_ratio(text), 3),
            "neg_src": sum(r["neg_src"] for r in seg_results),
            "neg_bn": sum(r["neg_bn"] for r in seg_results),
            "dups": sum(r["dups"] for r in seg_results),
            "attempts": max([r["attempts"] for r in seg_results], default=0),
            "strategy": "",
            "first_try_ok": all(r["first_try_ok"] for r in seg_results),
            "inline": sorted({u for r in seg_results for u in r["inline"]}),
            "tm": tm_hits + rule_hits == len(segs),
            "tm_hits": tm_hits,
            "rule_hits": rule_hits,
            "redacted": n_red,
            "n_sents": len(segs),
            "roundtrip_min": min([r["roundtrip"] for r in seg_results
                                  if r.get("roundtrip") is not None], default=None),
        })
    return out


# --------------------------------------------------------------------------- #
def report_status(f, i):
    return "accepted" if (f["ok"] and i["ok"]) else "needs_review"


def print_row(r, full=False):
    """Print one report; for review rows include the impression too."""
    cut = None if full else 160
    print("-" * 68)
    print(f"[uid {r['uid']} | {r['bn_status']}, reward {r['bn_reward']}, "
          f"attempts {r['bn_attempts']}"
          + (f" | {r['bn_fail_reasons']}" if r["bn_fail_reasons"] else "")
          + (f" | inline: {r['bn_inline_terms']}" if r["bn_inline_terms"] else "")
          + (f" | redacted sentences: {r['bn_redacted_sentences']}"
             if r["bn_redacted_sentences"] else "")
          + "]")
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
    ap.add_argument("--tm", default=os.path.join(here, "lexicon", "translation_memory.csv"),
                    help="Translation memory CSV (en_sentence, bn_sentence).")
    ap.add_argument("--out", default=os.path.join(default_dir, "manifest_bn.csv"))
    ap.add_argument("--log", default=os.path.join(default_dir, "bn_attempt_log.csv"))
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--fp16", action="store_true",
                    help="Load the model in half precision (needed for nllb-200-3.3B on a 16 GB GPU).")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--max-attempts", type=int, default=len(STRATEGIES),
                    help=f"How many strategies to try (1..{len(STRATEGIES)}).")
    ap.add_argument("--max-latin", type=float, default=0.10,
                    help="Max share of English words before a translation fails.")
    ap.add_argument("--limit", type=int, default=None, help="Use only the first N rows.")
    ap.add_argument("--offset", type=int, default=0,
                    help="Skip the first N rows (test on reports not used before).")
    ap.add_argument("--show-review", type=int, default=5,
                    help="How many needs_review reports to print in full.")
    ap.add_argument("--roundtrip", choices=["off", "report", "gate"], default="report",
                    help="Back-translate passing sentences and score them with chrF. "
                         "report: score and list the lowest (to calibrate); "
                         "gate: also fail sentences below --roundtrip-min.")
    ap.add_argument("--roundtrip-min", type=float, default=0.35,
                    help="chrF (0..1) below which a sentence fails in gate mode.")
    ap.add_argument("--leak-policy", choices=["strict", "codemix"], default="strict",
                    help="strict: any English word fails; codemix: only English "
                         "function words fail, English medical terms allowed.")
    ap.add_argument("--reuse", default=None,
                    help="A previous run's <out>_sentences.csv: keep its accepted, English-free "
                         "translations and re-translate only the rest.")
    ap.add_argument("--device", default=None, help="cuda / cpu (auto if unset).")
    args, _ = ap.parse_known_args()
    global LEAK_POLICY
    LEAK_POLICY = args.leak_policy

    for p in (args.manifest, args.lexicon):
        if not os.path.isfile(p):
            sys.exit(f"[ERROR] not found: {p}")

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("[warn] running on CPU -- this will be slow. Use a Kaggle GPU session.")

    df = pd.read_csv(args.manifest)
    df = df.iloc[args.offset:]
    if args.limit:
        df = df.head(args.limit)
    df = df.reset_index(drop=True)

    mask_terms = load_lexicon(args.lexicon, MASK_CATEGORIES)
    repair_terms = load_lexicon(args.lexicon, REPAIR_CATEGORIES)
    tm = load_tm(args.tm)
    strategies = STRATEGIES[:max(1, min(args.max_attempts, len(STRATEGIES)))]
    print(f"[lexicon] {len(mask_terms)} terms masked, {len(repair_terms)} used for repair")
    print(f"[memory] {len(tm)} verified sentences in translation memory")
    print(f"[data] {len(df)} studies (rows {args.offset}..{args.offset + len(df) - 1}), "
          f"up to {len(strategies)} attempts per sentence")

    translate, back_translate = build_translator(args.model, device, args.batch_size,
                                                 args.max_len, fp16=args.fp16)
    rt = {"fn": back_translate, "mode": args.roundtrip, "min": args.roundtrip_min}

    log, cache = [], {}
    reuse = load_reuse(args.reuse)
    if args.reuse:
        print(f"[reuse] {len(reuse)} accepted, English-free sentences in {args.reuse}")
    uids = df["uid"].tolist()
    # Prefer the marked copies (from prepare_iu_xray.py) so sentences damaged
    # by de-identification are flagged. Older manifests fall back to plain text.
    fcol = "findings_marked" if "findings_marked" in df.columns else "findings"
    icol = "impression_marked" if "impression_marked" in df.columns else "impression"
    if fcol == "findings":
        print("[warn] manifest has no *_marked columns; re-run prepare_iu_xray.py "
              "to flag de-identification damage")
    df[fcol] = df[fcol].fillna("")
    res_f = translate_field(df[fcol].tolist(), uids, "findings", mask_terms,
                            repair_terms, translate, strategies, args.max_latin, log,
                            tm=tm, cache=cache, rt=rt, reuse=reuse)
    imp = df[icol].fillna("").tolist() if icol in df.columns else [""] * len(df)
    res_i = translate_field(imp, uids, "impression", mask_terms, repair_terms,
                            translate, strategies, args.max_latin, log, tm=tm, cache=cache,
                            rt=rt, reuse=reuse)

    df["findings_bn"] = [r["text"] for r in res_f]
    df["impression_bn"] = [r["text"] for r in res_i]
    df["report_full_bn"] = (df["findings_bn"] + " " + df["impression_bn"]).str.strip()

    pairs = list(zip(res_f, res_i))
    df["bn_status"] = [report_status(f, i) for f, i in pairs]
    df["bn_reward"] = [round(min(f["reward"], i["reward"]), 4) for f, i in pairs]
    df["bn_attempts"] = [max(f["attempts"], i["attempts"]) for f, i in pairs]
    df["bn_fail_reasons"] = [";".join(sorted(set(f["reasons"]) | set(i["reasons"])))
                             for f, i in pairs]
    df["bn_inline_terms"] = [";".join(sorted(set(f["inline"]) | set(i["inline"])))
                             for f, i in pairs]
    df["bn_redacted_sentences"] = [f["redacted"] + i["redacted"] for f, i in pairs]
    df["bn_lost_terms"] = [f["lost"] + i["lost"] for f, i in pairs]
    df["bn_neg_src"] = [f["neg_src"] + i["neg_src"] for f, i in pairs]
    df["bn_neg_bn"] = [f["neg_bn"] + i["neg_bn"] for f, i in pairs]
    df["bn_sentences"] = [f["n_sents"] + i["n_sents"] for f, i in pairs]
    df["bn_tm_sentences"] = [f["tm_hits"] + i["tm_hits"] for f, i in pairs]
    df["bn_rule_sentences"] = [f["rule_hits"] + i["rule_hits"] for f, i in pairs]
    df["bn_latin_ratio"] = df["report_full_bn"].map(latin_ratio).round(3)
    df["bn_english_words"] = df["report_full_bn"].map(lambda t: ";".join(leaked_words(t)))
    df["bn_roundtrip_min"] = [min([x for x in (f["roundtrip_min"], i["roundtrip_min"])
                                   if x is not None], default=None) for f, i in pairs]
    df["bn_qa_ok"] = (df["bn_status"] == "accepted").astype(int)
    first_ok = [int(f["first_try_ok"] and i["first_try_ok"]) for f, i in pairs]

    df.to_csv(args.out, index=False)
    pd.DataFrame(log).to_csv(args.log, index=False)

    # every unique model-translated sentence with its final translation, for
    # human review and for comparing models on the same sentences
    sent_rows = [{"sentence": k, "bn": r["text"], "back": r.get("back", ""),
                  "chrf": r.get("roundtrip"), "ok": int(r["ok"]),
                  "inline": ";".join(r.get("inline") or []),
                  "reasons": ";".join(r["reasons"]), "attempts": r.get("attempts"),
                  "model": args.model}
                 for k, r in cache.items()]
    sent_path = os.path.splitext(args.out)[0] + "_sentences.csv"
    if sent_rows:
        pd.DataFrame(sent_rows).to_csv(sent_path, index=False)
    rt_rows = [r for r in sent_rows if r["chrf"] is not None]
    rt_path = sent_path

    # ------------------------------------------------------------------ #
    n = len(df)
    status = Counter(df["bn_status"])
    n_first = sum(first_ok)
    n_sent = int(df["bn_sentences"].sum())
    n_tm = int(df["bn_tm_sentences"].sum())
    n_rule = int(df["bn_rule_sentences"].sum())
    attempts_hist = Counter(df.loc[df.bn_status == "accepted", "bn_attempts"])
    review = df[df.bn_status == "needs_review"]
    reason_counts = Counter(r for rs in review["bn_fail_reasons"] for r in rs.split(";") if r)
    pct = lambda x: f"{x}  ({100 * x / n:.1f}%)"

    print("\n" + "=" * 68)
    print("BENGALI CORPUS BUILT  (sentence-level, self-verifying)")
    print("=" * 68)
    print(f"studies                      : {n}")
    print(f"sentences                    : {n_sent}")
    print(f"  from translation memory    : {n_tm}  ({100 * n_tm / max(n_sent, 1):.1f}%)")
    print(f"  list numbers (rule)        : {n_rule}")
    print(f"  unique sentences to model  : {len(cache)}")
    n_reused = sum(1 for r in cache.values() if r.get("reused"))
    if args.reuse:
        print(f"    reused from previous run : {n_reused}  "
              f"(re-translated: {len(cache) - n_reused})")
    print(f"passed on first attempt      : {pct(n_first)}")
    n_inline = int(((df.bn_status == "accepted") & (df.bn_inline_terms != "")).sum())
    n_red = int((df.bn_redacted_sentences > 0).sum())
    print(f"accepted                     : {pct(status['accepted'])}")
    print(f"  of which a term was inlined: {n_inline}  (presence verified)")
    print(f"needs review                 : {pct(status['needs_review'])}")
    print(f"reports with de-id damage    : {pct(n_red)}  (bn_redacted_sentences > 0)")
    print(f"leak policy                  : {LEAK_POLICY}")
    print(f"mean reward                  : {df['bn_reward'].mean():.3f}")
    print("accepted at attempt          : "
          + ", ".join(f"#{k}: {attempts_hist[k]}" for k in sorted(attempts_hist)))
    if reason_counts:
        print("why reviews failed           : "
              + ", ".join(f"{r} {c}" for r, c in reason_counts.most_common()))
    print(f"output                       : {args.out}")
    print(f"attempt log                  : {args.log}")
    print("-" * 68)

    print("\nSAMPLE (first clean accepted):")
    accepted = df[df.bn_status == "accepted"]
    for idx in list(accepted.index[:1]):
        print_row(df.loc[idx])

    if rt_rows:
        sc = pd.Series([r["chrf"] for r in rt_rows])
        q = sc.quantile([0.05, 0.10, 0.25, 0.50]).round(3).tolist()
        print(f"\nROUND-TRIP chrF ({args.roundtrip}, {len(sc)} unique sentences): "
              f"p5 {q[0]}  p10 {q[1]}  p25 {q[2]}  median {q[3]}")
        print(f"  all sentences: {sent_path}")
        print("  lowest-scoring sentences that passed the rule checks:")
        low = sorted((r for r in rt_rows if "roundtrip_low" not in r["reasons"]
                      or args.roundtrip == "report"), key=lambda r: r["chrf"])[:10]
        for r in low:
            print(f"  [{r['chrf']:.3f}] EN  : {r['sentence']}")
            print(f"          BN  : {r['bn']}")
            print(f"          BACK: {r['back']}")

    leaked = Counter(w.lower() for ws in df["bn_english_words"] for w in ws.split(";") if w)
    if leaked:
        print("\nENGLISH LEFT IN OUTPUT (top 20; candidates for the lexicon):")
        print("  " + ", ".join(f"{w} {c}" for w, c in leaked.most_common(20)))

    inl = df[(df.bn_status == "accepted") & (df.bn_inline_terms != "")]
    if len(inl):
        print(f"\nACCEPTED VIA INLINE TERM (first {min(2, len(inl))} of {len(inl)}):")
        for idx in list(inl.index[:2]):
            print_row(df.loc[idx], full=True)

    if len(review):
        print(f"\nNEEDS REVIEW (first {min(args.show_review, len(review))} of {len(review)}):")
        for idx in list(review.index[:args.show_review]):
            print_row(df.loc[idx], full=True)
    print("=" * 68)
    print("\nThe verifier only catches what it checks. Have a clinician review a")
    print("stratified sample, including some 'accepted' reports, before training.\n")


if __name__ == "__main__":
    main()
