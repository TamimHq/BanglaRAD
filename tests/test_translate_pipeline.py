"""
Offline tests for the self-verifying translation loop.

No GPU or model needed: a fake translator stands in for NLLB and fails in
known ways, so we can check that the verifier catches each failure and the
loop retries until it finds a good translation.

Run:  python tests/test_translate_pipeline.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "data"))

import pandas as pd  # noqa: E402
import translate_reports as tr  # noqa: E402

LEX = os.path.join(HERE, "..", "data", "lexicon", "bn_radiology_terms.csv")
MASK = tr.load_lexicon(LEX, tr.MASK_CATEGORIES)
REPAIR = tr.load_lexicon(LEX, tr.REPAIR_CATEGORIES)


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        raise SystemExit(1)


# ----------------------------------------------------------------- verifier
def test_verifier():
    src = "There is no pulmonary edema."
    good = tr.verify(src, "কোনো পালমোনারি ইডিমা নেই।", 1, 1, 0, 0.10)
    check("good translation passes", good["ok"] and good["reward"] == 1.0)

    flipped = tr.verify(src, "না পালমোনারি ইডিমা আছে।", 1, 1, 0, 0.10)
    check("'না ... আছে' flagged as negation flip", "negation_flip" in flipped["reasons"])

    missing = tr.verify(src, "পালমোনারি ইডিমা আছে।", 1, 1, 0, 0.10)
    check("missing negation flagged", "negation_missing" in missing["reasons"])

    lost = tr.verify(src, "কোনো নেই।", 1, 0, 0, 0.10)
    check("lost clinical term flagged", "lost_term" in lost["reasons"])

    leak = tr.verify("Midline sternotomy. Enlarged pulmonary arteries.",
                     "Midline sternotomy . Pulmonary arteries বর্ধিত .", 0, 0, 0, 0.10)
    check("English leak flagged", "english_leak" in leak["reasons"])

    loop = tr.verify("The lungs are clear bilaterally.", " ".join(["ফুসফুস"] * 20), 0, 0, 0, 0.10)
    check("looping output flagged by length", "length" in loop["reasons"])
    short = tr.verify("Clear lungs.", "ফুসফুস দুটি সম্পূর্ণ পরিষ্কার", 0, 0, 0, 0.10)
    check("short sentences skip the length check", "length" not in short["reasons"])

    check("bad translations score lower than good",
          max(flipped["reward"], lost["reward"], leak["reward"]) < good["reward"])


# ----------------------------------------------------------------- repair
def test_repair():
    out = tr.repair("Pulmonary arteries enlarged . পরিষ্কার lungs .", REPAIR)
    check("repair replaces leaked lexicon words", "enlarged" not in out and "lungs" not in out)
    check("repair leaves Bengali untouched", "পরিষ্কার" in out)


# ----------------------------------------------------------------- loop
def make_fake_translator():
    """Each strategy fails differently; only sentence splitting succeeds."""
    calls = []

    def translate(texts, gen):
        calls.append((len(texts), dict(gen)))
        outs = []
        for t in texts:
            ph = [p for p in tr.PH_RE.findall(t)]
            if gen.get("num_beams") == 4:                     # attempt 1: flips negation
                outs.append("না " + " ".join(f"__T{p}__" for p in ph) + " আছে।")
            elif gen.get("num_beams") == 8:                   # attempt 2: drops a term
                outs.append("কোনো নেই।")
            else:                                             # sentence-level: correct
                if "no" in t.lower().split():
                    outs.append("কোনো " + " ".join(f"__T{p}__" for p in ph) + " নেই।")
                else:
                    outs.append("মৃদু " + " ".join(f"__T{p}__" for p in ph) + "।")
        return outs

    return translate, calls


def test_loop_retries_until_good():
    translate, calls = make_fake_translator()
    log = []
    texts = ["There is no pulmonary edema. Mild cardiomegaly.", ""]
    res = tr.translate_field(texts, [1, 2], "findings", MASK, REPAIR,
                             translate, tr.STRATEGIES, 0.10, log)

    r = res[0]
    check("bad first attempt was rejected", not r["first_try_ok"])
    check("loop kept retrying and accepted a later attempt", r["ok"] and r["attempts"] >= 3)
    check("accepted text has correct negation", "নেই" in r["text"] and "আছে" not in r["text"])
    check("accepted text keeps both clinical terms",
          "পালমোনারি ইডিমা" in r["text"] and "কার্ডিওমেগালি" in r["text"])
    check("empty field is accepted without translating", res[1]["ok"] and res[1]["attempts"] == 0)
    # two sentences, each tried r["attempts"] times
    check("every attempt was logged (per sentence)", len(log) == 2 * r["attempts"])
    check("rewards in log rise to the accepted attempt", log[-1]["reward"] > log[0]["reward"])


def test_loop_stops_when_first_attempt_passes():
    def always_good(texts, gen):
        return ["কোনো " + " ".join(f"__T{p}__" for p in tr.PH_RE.findall(t)) + " নেই।"
                for t in texts]
    log = []
    res = tr.translate_field(["No pleural effusion."], [1], "findings", MASK, REPAIR,
                             always_good, tr.STRATEGIES, 0.10, log)
    check("good first attempt accepted immediately", res[0]["ok"] and res[0]["attempts"] == 1)
    check("no retries wasted", len(log) == 1)


def test_best_effort_when_all_fail():
    def always_bad(texts, gen):
        return ["না আছে।" for _ in texts]
    log = []
    res = tr.translate_field(["No pleural effusion."], [1], "findings", MASK, REPAIR,
                             always_bad, tr.STRATEGIES, 0.10, log)
    check("all strategies tried before giving up", res[0]["attempts"] == len(tr.STRATEGIES))
    check("result flagged for review, not accepted", not res[0]["ok"])


# ----------------------------------------------------------------- fixes from first real run
def test_mangled_placeholder_recovered():
    # Real NLLB output from the Kaggle run: "__T1__" came back as "_ T1__".
    out, surv, dups = tr.substitute("পরিষ্কার _ T1__ . নীচে ।", {1: "ফুসফুস"})
    check("mangled placeholder '_ T1__' is still substituted", "ফুসফুস" in out and surv == 1)
    check("no raw placeholder left in output", "T1" not in out and "_" not in out)
    out2, surv2, _ = tr.substitute("কোনো __ T 0 __ নেই", {0: "প্লুরাল ইফিউশন"})
    check("spaced placeholder '__ T 0 __' is substituted", surv2 == 1 and "প্লুরাল ইফিউশন" in out2)


def test_verb_suffix_negation():
    v = tr.verify("No pleural effusion is seen.", "প্লুরাল ইফিউশন দেখা যায়নি।", 0, 0, 0, 0.10)
    check("negation as verb suffix (যায়নি) is recognised", v["ok"])
    v2 = tr.verify("Pneumothorax is not identified.", "নিউমোথোরাক্স পাওয়া যায়নি।", 0, 0, 0, 0.10)
    check("'not identified' -> পাওয়া যায়নি passes", v2["ok"])
    v3 = tr.verify("No pleural effusion.", "প্লুরাল ইফিউশন দেখা যায়।", 0, 0, 0, 0.10)
    check("affirmative verb (যায়) without -নি still fails", "negation_missing" in v3["reasons"])


# ----------------------------------------------------------------- fixes from second real run
def test_real_run_2_cases():
    # uid 13 impression: emphatic -ই on ছাড়া
    v = tr.verify("Borderline enlargement of the cardiac silhouette without acute pulmonary disease.",
                  "তীব্র ফুসফুসের রোগ ছাড়াই হৃদপিণ্ডের আকৃতি এর সীমান্ত প্রসারিত।", 0, 0, 0, 0.10)
    check("uid 13: ছাড়াই recognised as negation", "negation_missing" not in v["reasons"])

    # uid 14: one Bengali verb negates two coordinated nouns
    v = tr.verify("No focal alveolar consolidation, no definite pleural effusion seen. "
                  "Scattered markings, no typical findings of pulmonary edema.",
                  "কোন ফোকাল আলভেওলার কনসোলিডেশন, কোন নির্দিষ্ট প্লুরাল ইফিউশন দেখা যায়নি। "
                  "বিক্ষিপ্ত চিহ্নিতকরণ, পালমোনারি ইডিমা এর কোনও সাধারণ ফলাফল নেই।", 0, 0, 0, 0.10)
    check("uid 14: one verb covering two 'no's passes", v["ok"])

    # uid 36: no evidence ... / without acute ...
    v = tr.verify("Specifically, no evidence of focal consolidation. Structures are without acute abnormality.",
                  "বিশেষত, ফোকাল কনসোলিডেশন এর কোনও প্রমাণ নেই। কাঠামো তীব্র অস্বাভাবিকতা ছাড়াই।",
                  0, 0, 0, 0.10)
    check("uid 36: নেই + ছাড়াই passes", v["ok"])

    # uid 18: "No pneumothorax" -> "না নিউমোথোরাক্স ." is malformed and must fail
    v = tr.verify("No typical findings of pulmonary edema. No pneumothorax.",
                  "পালমোনারি ইডিমা এর কোন সাধারণ ফলাফল পাওয়া যায়নি। না নিউমোথোরাক্স .", 0, 0, 0, 0.10)
    check("uid 18: sentence starting with না is flagged", "negation_malformed" in v["reasons"])

    # a genuinely missing negation must still fail
    v = tr.verify("No pleural effusion. No pneumothorax.",
                  "প্লুরাল ইফিউশন নেই। নিউমোথোরাক্স আছে।", 0, 0, 0, 0.10)
    check("dropped negation in one of two sentences still fails", "negation_missing" in v["reasons"])


def test_meaning_errors_are_masked():
    # MT turned these into wrong-meaning Bengali; they must now be masked.
    for term in ["unremarkable", "interstitial", "mediastinal", "normally inflated",
                 "borderline", "cardiopulmonary", "sternotomy", "hilar"]:
        m, mp = tr.mask(f"The finding is {term}.", MASK)
        check(f"'{term}' is masked before MT", "__T" in m and len(mp) == 1)
    m, mp = tr.mask("Cardio mediastinal silhouette is unremarkable.", MASK)
    out, surv, _ = tr.substitute("__T0__ __T1__।", mp)
    check("uid 36: unremarkable -> স্বাভাবিক, never অসাধারণ", "স্বাভাবিক" in out and "অসাধারণ" not in out)


# ----------------------------------------------------------------- fixes from third real run
def test_real_run_3_cases():
    # uid 5/12/17 impression: the adjective placeholder was dropped. The whole
    # phrase is now one placeholder, so the impression is a simple "No __T0__."
    m, mp = tr.mask("No acute cardiopulmonary abnormality.", MASK)
    check("impression phrase masked as ONE placeholder", len(mp) == 1 and m.strip().startswith("No"))
    out, surv, _ = tr.substitute("কোনো __T0__ নেই।", mp)
    check("impression keeps 'cardiopulmonary'", "কার্ডিওপালমোনারি" in out and surv == 1)

    # uid 17: plural leaked as English ("pleural effusions")
    m, mp = tr.mask("No pleural effusions.", MASK)
    check("plural 'effusions' is masked", len(mp) == 1)
    m, mp = tr.mask("No suspicious pulmonary opacities.", MASK)
    check("plural 'opacities' (y -> ies) is masked", len(mp) == 1)
    check("repair fixes leaked plural",
          "effusions" not in tr.repair("pleural effusions নেই।", REPAIR))

    # uid 5: "Cholecystectomy clips are present" -> "... ক্লিপ নেই" (negation ADDED)
    v = tr.verify("There is no pneumothorax. Cholecystectomy clips are present.",
                  "নিউমোথোরাক্স নেই। কোলেসিস্টেকটমি ক্লিপ নেই।", 0, 0, 0, 0.10)
    check("uid 5: added negation on a positive finding is flagged", "negation_added" in v["reasons"])
    v = tr.verify("There is no pneumothorax. Cholecystectomy clips are present.",
                  "নিউমোথোরাক্স নেই। কোলেসিস্টেকটমি ক্লিপ রয়েছে।", 0, 0, 0, 0.10)
    check("correct version of uid 5 passes", v["ok"])

    # uid 6 / 18: negation verb genuinely missing -> must still fail
    v = tr.verify("No pneumothorax or large pleural effusion.",
                  "কোন নিউমোথোরাক্স বা বড় প্লুরাল ইফিউশন .", 0, 0, 0, 0.10)
    check("uid 6: 'কোন X বা Y' with no verb is flagged", "negation_missing" in v["reasons"])

    # uid 5: pulmonary vasculature must not become 'nervous system'
    m, mp = tr.mask("The pulmonary vasculature is within normal limits.", MASK)
    out, _, _ = tr.substitute(m, mp)
    check("pulmonary vasculature pinned to lexicon", "স্নায়ুতন্ত্র" not in out and "ভাস্কুলেচার" in out)


def test_inline_fallback():
    """Translator always drops placeholder 0. The first three strategies fail
    with lost_term; the last writes the Bengali term into the sentence and
    succeeds only because that term is present in the output."""
    def drops_t0(texts, gen):
        outs = []
        for t in texts:
            keep = [p for p in tr.PH_RE.findall(t) if p != "0"]
            body = " ".join(f"__T{p}__" for p in keep) or "তীব্র কার্ডিওপালমোনারি অস্বাভাবিকতা"
            outs.append(("কোনো " + body + " নেই।") if "no" in t.lower().split() else body + "।")
        return outs
    log = []
    res = tr.translate_field(["No acute cardiopulmonary abnormality."], [1], "impression",
                             MASK, REPAIR, drops_t0, tr.STRATEGIES, 0.10, log)
    r = res[0]
    check("inline attempt accepted on the last strategy",
          r["ok"] and r["attempts"] == len(tr.STRATEGIES))
    check("the inlined term is recorded", "acute cardiopulmonary abnormality" in r["inline"])
    check("earlier attempts were logged as lost_term",
          all("lost_term" in e["reasons"] for e in log[:len(tr.STRATEGIES) - 1]))


def test_inline_fallback_fails_if_term_dropped_again():
    # uid 163: "no airspace opacities to suggest pneumonia" ->
    # "no reason to be infected with pneumonia". The old fallback accepted it.
    def drops_everything(texts, gen):
        return ["নিউমোনিয়ায় আক্রান্ত হওয়ার কোনো কারণ নেই।" for _ in texts]
    log = []
    res = tr.translate_field(["There are no airspace opacities to suggest pneumonia."], [1],
                             "findings", MASK, REPAIR, drops_everything, tr.STRATEGIES,
                             0.10, log)
    check("uid 163: finding dropped even when inlined -> needs review, not accepted",
          not res[0]["ok"] and "lost_term" in res[0]["reasons"])


# ----------------------------------------------------------------- sentence-level pipeline
def test_rewrite_verbless():
    check("'No pneumothorax.' rewritten",
          tr.rewrite_verbless("No pneumothorax.") == "There is no pneumothorax.")
    check("'Negative acute ...' rewritten",
          tr.rewrite_verbless("Negative acute cardiopulmonary abnormality.")
          == "There is no acute cardiopulmonary abnormality.")
    check("'Negative for X' rewritten",
          tr.rewrite_verbless("Negative for pneumoperitoneum.") == "There is no pneumoperitoneum.")
    keep = "No focal consolidation, no definite pleural effusion seen."
    check("sentence with a verb is left alone", tr.rewrite_verbless(keep) == keep)
    check("non-negated sentence left alone", tr.rewrite_verbless("Clear lungs.") == "Clear lungs.")


def test_negative_counts_as_negation():
    v = tr.verify("Negative acute cardiopulmonary abnormality.",
                  "নেতিবাচক তীব্র কার্ডিওপালমোনারি অস্বাভাবিকতা।", 0, 0, 0, 0.10)
    check("uid 30: 'Negative' alone is a source negation (no false negation_added)",
          "negation_added" not in v["reasons"])


def test_translation_memory_bypasses_model():
    tm = tr.load_tm(os.path.join(HERE, "..", "data", "lexicon", "translation_memory.csv"))
    check("translation memory loads", len(tm) > 0)

    def must_not_be_called(texts, gen):
        raise AssertionError("model called for a sentence in memory")
    log = []
    res = tr.translate_field(["No pneumothorax. Lungs are clear."], [1], "findings",
                             MASK, REPAIR, must_not_be_called, tr.STRATEGIES, 0.10,
                             log, tm=tm)
    r = res[0]
    check("memory sentences need no model call", r["ok"] and r["tm_hits"] == 2 and not log)
    check("memory output is the verified Bengali", r["text"] == "নিউমোথোরাক্স নেই। ফুসফুস পরিষ্কার।")
    check("lookup ignores case and spacing",
          tr.norm_sentence("  no PNEUMOTHORAX . ") == tr.norm_sentence("No pneumothorax."))


def test_cache_translates_each_sentence_once():
    calls = []

    def counting(texts, gen):
        calls.extend(texts)
        return ["কোনো " + " ".join(f"__T{p}__" for p in tr.PH_RE.findall(t)) + " নেই।"
                for t in texts]
    log, cache = [], {}
    texts = ["There is no pleural effusion."] * 5
    res = tr.translate_field(texts, [1, 2, 3, 4, 5], "findings", MASK, REPAIR,
                             counting, tr.STRATEGIES, 0.10, log, cache=cache)
    check("identical sentence across 5 reports translated once", len(calls) == 1)
    check("all 5 reports get the translation", all(r["ok"] and r["text"] for r in res))


def test_mixed_report_memory_plus_model():
    tm = {tr.norm_sentence("No pneumothorax."): "নিউমোথোরাক্স নেই।"}

    def good(texts, gen):
        return ["মৃদু " + " ".join(f"__T{p}__" for p in tr.PH_RE.findall(t)) + "।" for t in texts]
    log = []
    res = tr.translate_field(["Mild cardiomegaly. No pneumothorax."], [1], "findings",
                             MASK, REPAIR, good, tr.STRATEGIES, 0.10, log, tm=tm)
    r = res[0]
    check("report mixes model and memory sentences in order",
          r["text"] == "মৃদু কার্ডিওমেগালি। নিউমোথোরাক্স নেই।" and r["tm_hits"] == 1)


def test_report_status():
    ok = {"ok": True, "unmasked": []}
    bad = {"ok": False, "unmasked": []}
    check("clean -> accepted", tr.report_status(ok, ok) == "accepted")
    check("any failure -> needs_review", tr.report_status(bad, ok) == "needs_review")


# ----------------------------------------------------------------- fixes from runs 5a/5b
def test_repeated_term_keeps_every_occurrence():
    # uid 25: the second "pleural effusion" was deleted as a duplicate.
    src = "There is moderate left pleural effusion and small right pleural effusion."
    m, mp = tr.mask(src, MASK)
    check("each occurrence gets its own placeholder", len(mp) == 2)
    out, surv, dups = tr.substitute(
        "মাঝারি বাম " + " ".join(f"__T{i}__" for i in [0]) + " এবং ছোট ডান " + "__T1__" + " আছে।", mp)
    check("both effusions survive", out.count("প্লুরাল ইফিউশন") == 2 and surv == 2 and dups == 0)
    out, surv, _ = tr.substitute("মাঝারি বাম __T0__ এবং ছোট ডান আছে।", mp)
    check("dropping the second one is now reported as lost", surv == 1)


def test_translation_memory_entries_pass_the_checker():
    # Memory sentences skip the checker at run time, so check my drafts here.
    tm = pd.read_csv(os.path.join(HERE, "..", "data", "lexicon", "translation_memory.csv"))
    bad = []
    for _, r in tm.iterrows():
        v = tr.verify(r["en_sentence"], r["bn_sentence"], 0, 0, 0, 0.10)
        if not v["ok"]:
            bad.append((r["en_sentence"], v["reasons"]))
    for b in bad:
        print("    memory entry fails:", b)
    check(f"all {len(tm)} memory entries pass the checker", not bad)


def test_list_markers_and_abbreviations():
    check("'1.' becomes Bengali numeral", tr.list_marker("1.") == "১.")
    check("'2)' becomes Bengali numeral", tr.list_marker("2)") == "২.")
    check("a real sentence is not a list marker", tr.list_marker("1.9 cm nodule.") is None)

    def never(texts, gen):
        raise AssertionError("model called for a list marker")
    log = []
    res = tr.translate_field(["1."], [1], "impression", MASK, REPAIR, never,
                             tr.STRATEGIES, 0.10, log)
    check("list marker skips the model", res[0]["text"] == "১." and res[0]["rule_hits"] == 1)
    check("CABG is not counted as English leakage",
          tr.latin_ratio("স্ট্যাটাস পোস্ট স্টার্নোটমি এবং CABG।") == 0.0)
    check("a lowercase English word still is", tr.latin_ratio("বাম hemidiaphragm উঁচু") > 0)


def test_run5_false_alarms():
    v = tr.verify("Lungs are expanded and clear of airspace disease.",
                  "ফুসফুস প্রসারিত এবং এয়ারস্পেস ডিজিজ থেকে মুক্ত।", 0, 0, 0, 0.10)
    check("uid 24: 'clear of' counts as negation (no false negation_added)", v["ok"])
    check("uid 25: 'No visualized pneumothorax.' is rewritten",
          tr.rewrite_verbless("No visualized pneumothorax.") == "There is no visualized pneumothorax.")


# ----------------------------------------------------------------- fixes from run 6
def test_redaction_flagged():
    def good(texts, gen):
        return ["কাঠামো অক্ষত।" for _ in texts]
    log = []
    res = tr.translate_field([f"The {tr.REDACT} are intact. {tr.REDACT}. No pneumothorax."], [1],
                             "findings", MASK, REPAIR, good, tr.STRATEGIES, 0.10, log,
                             tm={tr.norm_sentence("No pneumothorax."): "নিউমোথোরাক্স নেই।"})
    r = res[0]
    check("de-id damaged sentence is flagged", r["redacted"] == 1)
    check("a sentence that was only XXXX is dropped", r["n_sents"] == 2)
    check("marker never reaches the output", tr.REDACT not in r["text"])


def test_leak_policy():
    t = "বাম hemidiaphragm উঁচু"
    check("strict: medical English word is leakage", tr.latin_ratio(t) > 0)
    tr.LEAK_POLICY = "codemix"
    try:
        check("codemix: medical English word allowed", tr.latin_ratio(t) == 0)
        check("codemix: English function words still leakage",
              tr.latin_ratio("ক্ষয়জনিত পরিবর্তন of the মেরুদণ্ড noted") > 0)
    finally:
        tr.LEAK_POLICY = "strict"
    check("leaked words are listed",
          tr.leaked_words("বাম hemidiaphragm এবং CABG") == ["hemidiaphragm"])


def test_run6_meaning_errors_pinned():
    for src, wrong in [("Left lower lobe infiltrate is present.", "অনুপ্রবেশ"),
                       ("There is degenerative joint disease.", "বিষণ্ন"),
                       ("A nodule in the right midlung is seen.", "পাউন্ড"),
                       ("PA and lateral views were taken.", "এপি")]:
        m, mp = tr.mask(src, MASK)
        out, _, _ = tr.substitute(m, mp)
        check(f"pinned, never '{wrong}': {src}", "__T" not in m or wrong not in out)
        check(f"masked: {src}", len(mp) >= 1)


# ----------------------------------------------------------------- fixes from run 7
def test_numbers_must_survive():
    v = tr.verify("Mass measuring 4.5 x 6.8 cm.", "ম্যাস পরিমাপ 4. 5 x 6. 8 সেন্টিমিটার।", 0, 0, 0, 0.10)
    check("uid 249: '4.5 x 6.8' -> '4. 5 x 6. 8' fails", "number_mismatch" in v["reasons"])
    v = tr.verify("Mass measuring 4.5 x 6.8 cm.", "ম্যাস পরিমাপ ৪.৫ x ৬.৮ সেন্টিমিটার।", 0, 0, 0, 0.10)
    check("Bengali digits '৪.৫' accepted", "number_mismatch" not in v["reasons"])
    v = tr.verify("Through the posterior 7th and 8th ribs.", "পিছনের ৭ম এবং ৮ম পাঁজরের মধ্য দিয়ে।",
                  0, 0, 0, 0.10)
    check("ordinals '7th' -> '৭ম' accepted", "number_mismatch" not in v["reasons"])


def test_imperative():
    v = tr.verify("Clear lungs bilaterally.", "দ্বিপাক্ষিকভাবে ফুসফুস পরিষ্কার করুন।", 0, 0, 0, 0.10)
    check("uid 301: 'clean the lungs' (করুন) fails", "imperative" in v["reasons"])
    v = tr.verify("Recommend CT of the chest.", "বুকের সিটি করার সুপারিশ করুন।", 0, 0, 0, 0.10)
    check("command allowed when English recommends", "imperative" not in v["reasons"])


def test_chrf():
    check("identical text scores 1", tr.chrf("No pneumothorax.", "No pneumothorax.") == 1.0)
    hi = tr.chrf("There is no pneumothorax.", "No pneumothorax is seen.")
    lo = tr.chrf("Clean the lungs on both sides.", "Clear lungs bilaterally.")
    lo2 = tr.chrf("Stable right side chronic lung otherwise no acute disease.",
                  "Stable right-sided chronic lung scarring otherwise no acute cardiopulmonary disease.")
    check("paraphrase scores higher than wrong meaning", hi > lo)
    check("dropped words lower the score", lo2 < 1.0)


def test_roundtrip_modes():
    def good(texts, gen):
        return ["ফুসফুস পরিষ্কার।" for _ in texts]
    def back_bad(texts):
        return ["Clean the kitchen." for _ in texts]
    def back_good(texts):
        return ["Lungs are clear." for _ in texts]
    src = ["The lungs are clear."]

    log = []
    res = tr.translate_field(src, [1], "findings", MASK, REPAIR, good, tr.STRATEGIES, 0.10, log,
                             rt={"fn": back_bad, "mode": "report", "min": 0.35})
    check("report mode: scored but not rejected",
          res[0]["ok"] and res[0]["roundtrip_min"] is not None and res[0]["roundtrip_min"] < 0.35)

    log = []
    res = tr.translate_field(src, [1], "findings", MASK, REPAIR, good, tr.STRATEGIES, 0.10, log,
                             rt={"fn": back_bad, "mode": "gate", "min": 0.35})
    check("gate mode: low round-trip rejected", not res[0]["ok"] and "roundtrip_low" in res[0]["reasons"])

    log = []
    res = tr.translate_field(src, [1], "findings", MASK, REPAIR, good, tr.STRATEGIES, 0.10, log,
                             rt={"fn": back_good, "mode": "gate", "min": 0.35})
    check("gate mode: good round-trip accepted", res[0]["ok"] and res[0]["roundtrip_min"] >= 0.35)
    check("round-trip runs only on attempts that passed the rules",
          log[-1]["back"] == "Lungs are clear." and all(e["back"] == "" for e in log[:-1]))


def test_run7_terms_masked():
    for term in ["vasculature", "scarring", "contrast", "malignancy", "bochdalek hernia"]:
        m, mp = tr.mask(f"There is {term} here.", MASK)
        check(f"'{term}' is masked", len(mp) == 1)


# ----------------------------------------------------------------- fixes from run 8
def test_without_inversion():
    src = "The lungs are clear without infiltrate."
    m, mp = tr.mask(src, MASK)
    lungs = [i for i, b in mp.items() if b == "ফুসফুস"][0]
    infil = [i for i, b in mp.items() if b == "ইনফিলট্রেট"][0]
    bad = f"__T{lungs}__ ছাড়া __T{infil}__ পরিষ্কার।"      # "infiltrate clear without lungs"
    good = f"__T{infil}__ ছাড়া __T{lungs}__ পরিষ্কার।"
    check("'clear without infiltrate' inverted is caught", tr.without_inverted(m, bad))
    check("correct order passes", not tr.without_inverted(m, good))

    m, mp = tr.mask("Lungs are clear without focal consolidation, effusion, or pneumothorax.", MASK)
    ids = list(mp)
    lungs = [i for i, b in mp.items() if b == "ফুসফুস"][0]
    last = [i for i in ids if i != lungs][-1]
    ok_bn = "".join(f"__T{i}__ , " for i in ids if i != lungs) + f"__T{last}__ ছাড়া __T{lungs}__ পরিষ্কার।"
    check("a list after 'without' is not a false alarm", not tr.without_inverted(m, ok_bn))
    check("'without evidence of X' -> 'প্রমাণ ছাড়াই' is not checked",
          not tr.without_inverted("lungs without evidence of __T0__", "__T0__ এর কোনো প্রমাণ ছাড়াই"))


def test_run8_terms_masked():
    for src, wrong in [("Heart size and vascularity are normal.", "নেশাগ্রস্ততা"),
                       ("Severe arthritic changes in both hips.", "কপাল"),
                       ("Mild tortuosity of the aorta.", "বাঁধা"),
                       ("Stable degenerative disc disease.", "বিষণ্ন"),
                       ("Anterior osteophytes of the thoracic spine.", "পূর্বের"),
                       ("Not visualized on lateral exam.", "পার্শ্ববর্তী"),
                       ("Bilateral breast prostheses are noted.", "প্রোটেজ"),
                       ("There is no evidence of pneumonia.", "ফুসফুস")]:
        m, mp = tr.mask(src, MASK)
        out, _, _ = tr.substitute(m, mp)
        check(f"pinned, never '{wrong}': {src}", len(mp) >= 1 and wrong not in out)


# ----------------------------------------------------------------- fixes from model comparison
def test_model_comparison_false_alarms():
    v = tr.verify("No non-calcified nodules are identified.",
                  "কোন নন-ক্যালসিফাইড নডিউল চিহ্নিত করা হয় নি।", 0, 0, 0, 0.10)
    check("'হয় নি' written apart counts as negation", "negation_missing" not in v["reasons"])
    v = tr.verify("Please note that fractures may not be demonstrated.",
                  "অনুগ্রহ করে মনে রাখবেন যে ফ্র্যাকচার প্রদর্শিত নাও হতে পারে।", 0, 0, 0, 0.10)
    check("'নাও' (না + emphatic ও) counts as negation", "negation_missing" not in v["reasons"])
    v = tr.verify("Concern for left subphrenic free air.",
                  "বাম সাবফ্রেনিক মুক্ত বাতাসের জন্য উদ্বেগ।", 0, 0, 0, 0.10)
    check("'free air' -> মুক্ত is not an added negation", "negation_added" not in v["reasons"])
    v = tr.verify("The lungs are free of focal airspace disease.",
                  "ফুসফুস ফোকাল এয়ারস্পেস ডিজিজ থেকে মুক্ত।", 0, 0, 0, 0.10)
    check("'free of' -> মুক্ত still counts as negation", v["ok"])
    v = tr.verify("Healed right 10th and left 9th rib fracture.",
                  "ডান দশম ও বাম নবম পাঁজর ভাঙা নিরাময়।", 0, 0, 0, 0.10)
    check("ordinals as Bengali words ('10th' -> দশম) are not missing numbers",
          "number_mismatch" not in v["reasons"])
    v = tr.verify("A 10 mm nodule.", "একটি মিমি নডিউল।", 0, 0, 0, 0.10)
    check("a truly missing number still fails", "number_mismatch" in v["reasons"])
    out, surv, _ = tr.substitute("বিবাসিলার __টি১__ এবং দ্বিপাক্ষিক __টি০__।",
                                 {0: "প্লুরাল ইফিউশন", 1: "এয়ারস্পেস অপাসিটি"})
    check("placeholder in Bengali script (__টি১__) is substituted",
          surv == 2 and "এয়ারস্পেস অপাসিটি" in out and "টি১" not in out)


def test_model_comparison_terms_masked():
    for src, wrong in [("Small right apical pneumothorax.", "উপকূলীয়"),
                       ("No acute air space infiltrate.", "বায়ুমণ্ডল"),
                       ("Bony thorax grossly unremarkable.", "গুরুতর"),
                       ("No evidence of pneumonia or aspiration.", "আকাঙ্ক্ষা"),
                       ("Consistent with known ascending aortic aneurysm.", "আপগ্রেডিং")]:
        m, mp = tr.mask(src, MASK)
        out, _, _ = tr.substitute(m, mp)
        check(f"pinned, never '{wrong}': {src}", len(mp) >= 1 and wrong not in out)


# ----------------------------------------------------------------- fixes from held-out evaluation
def test_laterality():
    v = tr.verify("Right mid lung nodule stable.", "ঠিক মাঝামাঝি ফুসফুস নডিউল স্থিতিশীল।", 0, 0, 0, 0.10)
    check("held-out #97: 'right' read as 'exactly' is caught", "laterality_missing" in v["reasons"])
    v = tr.verify("Right mid lung nodule stable.", "ডান মধ্য ফুসফুসে নডিউল স্থিতিশীল।", 0, 0, 0, 0.10)
    check("correct side passes", "laterality_missing" not in v["reasons"])
    v = tr.verify("Opacity in the left lower lobe.", "বাঁদিকে নিচের খণ্ডে অপাসিটি।", 0, 0, 0, 0.10)
    check("বাঁদিকে counts as left", "laterality_missing" not in v["reasons"])
    v = tr.verify("Right larger than left.", "ডানটা বড়।", 0, 0, 0, 0.10)
    check("a dropped second side is caught", "laterality_missing" in v["reasons"])


def test_heldout_terms_masked():
    for src, wrong in [("Vascular calcification is noted.", "স্নায়ু"),
                       ("There is mild vascular congestion.", "স্নায়বিক"),
                       ("Aorta is mildly tortuous.", "বাঁধা"),
                       ("The lungs are well inflated.", "উঁচু"),
                       ("Lucencies throughout the chest.", "উজ্জ্বলতা"),
                       ("Senescent changes of the spine.", "ক্ষতিকারক"),
                       ("No confluent lobar pneumonia.", "সমান্তরাল"),
                       ("No evidence for dislocation.", "প্রমাণ নেই।")]:
        m, mp = tr.mask(src, MASK)
        out, _, _ = tr.substitute(m, mp)
        check(f"pinned: {src}", len(mp) >= 1 and wrong not in out)



def test_reuse_skips_accepted_sentences():
    import tempfile
    sents = ["Heart size is normal.", "There is mild bibasilar atelectasis.", "The aorta is tortuous."]
    prev = pd.DataFrame([
        {"sentence": tr.norm_sentence(sents[0]), "bn": "হৃদপিণ্ডের আকার স্বাভাবিক।", "ok": 1,
         "attempts": 1, "chrf": 0.7, "back": "Heart size is normal."},
        # accepted earlier but English left in: must be re-translated
        {"sentence": tr.norm_sentence(sents[1]), "bn": "হালকা bibasilar অ্যাটেলেকটেসিস আছে।",
         "ok": 1, "attempts": 2, "chrf": "", "back": ""},
        # failed earlier: must be re-translated
        {"sentence": tr.norm_sentence(sents[2]), "bn": "মহাধমনী।", "ok": 0, "attempts": 4,
         "chrf": "", "back": ""},
    ])
    path = os.path.join(tempfile.mkdtemp(), "prev_sentences.csv")
    prev.to_csv(path, index=False)
    reuse = tr.load_reuse(path)
    check("reuse keeps only accepted, English-free sentences",
          list(reuse) == [tr.norm_sentence(sents[0])])

    sent_to_model = []

    def translate(texts, gen):
        sent_to_model.extend(texts)
        return [" ".join(f"__T{p}__" for p in tr.PH_RE.findall(t)) + " আছে।" for t in texts]

    res = tr.translate_field([" ".join(sents)], [1], "findings", MASK, REPAIR, translate,
                             tr.STRATEGIES, 0.10, [], tm={}, cache={}, reuse=reuse)
    check("reused sentence not sent to the model",
          not any("Heart size" in t for t in sent_to_model))
    check("other sentences re-translated", len(set(sent_to_model)) >= 2)
    check("reused text kept in the report",
          res[0]["text"].startswith("হৃদপিণ্ডের আকার স্বাভাবিক।"))

    # a reused translation that fails a current check is re-translated
    pd.DataFrame([{"sentence": tr.norm_sentence("There is no pneumothorax."),
                   "bn": "নিউমোথোরাক্স আছে।", "ok": 1, "attempts": 1, "chrf": "",
                   "back": ""}]).to_csv(path, index=False)
    sent_to_model.clear()
    tr.translate_field(["There is no pneumothorax."], [1], "findings", MASK, REPAIR, translate,
                       tr.STRATEGIES[:1], 0.10, [], tm={}, cache={}, reuse=tr.load_reuse(path))
    check("reuse re-checks with the current verifier", len(sent_to_model) == 1)

    # a lexicon term added since the earlier run sends the sentence back
    pd.DataFrame([{"sentence": tr.norm_sentence("Ankle."), "bn": "আঙুল।", "ok": 1,
                   "attempts": 1, "chrf": "", "back": ""},
                  {"sentence": tr.norm_sentence("There is no pleural effusion."),
                   "bn": "কোনো প্লুরাল ইফিউশন নেই।", "ok": 1, "attempts": 1, "chrf": "",
                   "back": ""}]).to_csv(path, index=False)
    sent_to_model.clear()
    tr.translate_field(["Ankle. There is no pleural effusion."], [1], "findings", MASK, REPAIR,
                       translate, tr.STRATEGIES[:1], 0.10, [], tm={}, cache={},
                       reuse=tr.load_reuse(path))
    check("reuse re-translates when a lexicon term is missing (ankle -> finger)",
          len(sent_to_model) == 1 and "effusion" not in sent_to_model[0].lower())


def test_redacted_fragments_dropped():
    R = tr.REDACT
    segs = tr.segment_text(f"Findings called to Dr. {R} at {R} p.m. Unremarkable. "
                           f"The {R} are intact. No {R}. .", {})
    eng = [d["english"] for d in segs]
    check("short redacted fragments dropped", not any(e in ("at p.m.", "No.", "No") for e in eng))
    check("short real sentence kept", "Unremarkable." in eng)
    check("longer redacted sentence kept and flagged",
          any(e.startswith("The are intact") and d["redacted"] for e, d in zip(eng, segs)))
    check("punctuation-only sentence dropped", all(any(c.isalnum() for c in e) for e in eng))


def test_repetition():
    src = "There is a mild dextro scoliotic curvature of the midthoracic spine."
    bad = "ডেক্সট্রো স্কোলিওটিক ডেক্সট্রো স্কোলিওটিক " + "ডেক্সট্রোস্কোলিওটিক " * 6 + "ডেক্স"
    check("run-2 degenerate repetition flagged", "repetition" in tr.verify(src, bad, 0, 0, 0, 0.1)["reasons"])
    check("three in a row flagged", tr.repetition_error("Small effusion.", "ছোট ছোট ছোট ইফিউশন।"))
    good = "কোনো ফোকাল কনসোলিডেশন, প্লুরাল ইফিউশন বা নিউমোথোরাক্স নেই।"
    check("normal sentence not flagged", not tr.repetition_error("No focal consolidation, effusion or pneumothorax.", good))
    lst = "ডান ফুসফুসে নোডিউল, বাম ফুসফুসে নোডিউল এবং ডান ফুসফুসে অপাসিটি আছে।"
    check("source-driven repeats not flagged",
          not tr.repetition_error("Right lung nodule, left lung nodule and right lung opacity.", lst))

if __name__ == "__main__":
    test_verifier()
    test_repair()
    test_loop_retries_until_good()
    test_loop_stops_when_first_attempt_passes()
    test_best_effort_when_all_fail()
    test_mangled_placeholder_recovered()
    test_verb_suffix_negation()
    test_real_run_2_cases()
    test_meaning_errors_are_masked()
    test_real_run_3_cases()
    test_inline_fallback()
    test_inline_fallback_fails_if_term_dropped_again()
    test_rewrite_verbless()
    test_negative_counts_as_negation()
    test_translation_memory_bypasses_model()
    test_cache_translates_each_sentence_once()
    test_mixed_report_memory_plus_model()
    test_report_status()
    test_repeated_term_keeps_every_occurrence()
    test_translation_memory_entries_pass_the_checker()
    test_list_markers_and_abbreviations()
    test_run5_false_alarms()
    test_redaction_flagged()
    test_leak_policy()
    test_run6_meaning_errors_pinned()
    test_numbers_must_survive()
    test_imperative()
    test_chrf()
    test_roundtrip_modes()
    test_run7_terms_masked()
    test_without_inversion()
    test_run8_terms_masked()
    test_model_comparison_false_alarms()
    test_model_comparison_terms_masked()
    test_laterality()
    test_heldout_terms_masked()
    test_reuse_skips_accepted_sentences()
    test_redacted_fragments_dropped()
    test_repetition()
    print("\nall tests passed")
