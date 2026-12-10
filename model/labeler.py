"""
labeler.py
==========
Rule-based finding labeler for English and Bengali chest X-ray reports.

For each report it returns the set of findings stated as PRESENT. A finding
mentioned only in a negated phrase ("no pleural effusion", "প্লুরাল ইফিউশন
নেই") is not present. Uncertain mentions ("may represent pneumonia") count as
present, as in most clinical-efficacy evaluations.

The same 14 findings are defined in both languages, so an English model and a
Bengali model can be compared on the same clinical scale, and the Bengali
labeler can be checked against the English one on the parallel corpus.

Negation
  English: a cue (no, without, negative for, free of, ...) negates the
  findings AFTER it in the same clause.
  Bengali: negation comes after what it negates ("X বা Y নেই", "X ছাড়া"), so
  a negation word negates the findings BEFORE it in the same clause.
  Clauses break at "but/however" (কিন্তু/তবে), at ";", and at a comma that
  starts a new statement.
"""
import re
import sys
import unicodedata
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from translate_reports import is_bn_negation  # noqa: E402

# Bengali has no \b that works with vowel signs; this marks "word starts here"
# so পিণ্ড (mass) does not match inside হৃদপিণ্ড (heart)
BN_START = r"(?<![\u0980-\u09FF])"

FINDINGS = {
    # name: (English patterns, Bengali patterns)
    "cardiomegaly": (
        [r"cardiomegaly", r"(heart|cardiac silhouette|cardiac) (size )?(is |are |appears |remains )?"
         r"(mildly |moderately |markedly |borderline |slightly )?(enlarged|enlargement)",
         r"enlarged (heart|cardiac)", r"cardiac enlargement"],
        [r"কার্ডিওমেগালি", r"(হৃদপিণ্ড|হার্ট|কার্ডিয়াক)\S*(\s+\S+){0,3}?\s+(বড়|বর্ধিত|প্রসারিত)",
         r"(বড়|বর্ধিত|প্রসারিত)\s+(হৃদপিণ্ড|হার্ট)"]),
    "pleural_effusion": (
        [r"(?<!pericardial )effusion"],
        [r"(?<!পেরিকার্ডিয়াল )ইফিউশন", r"তরল জমা"]),
    "pneumothorax": (
        [r"pneumothora"],
        [r"নিউমোথোরা", r"ফুসফুসে বাতাস জমা"]),
    "airspace_disease": (
        [r"consolidat", r"airspace disease", r"air space disease", r"infiltrat", r"pneumonia"],
        [r"কনসোলিডেশন", r"জমাট বাঁধা", r"এয়ারস্পেস ডিজিজ", r"এরিয়া ডিজিজ", r"বায়ুথলির রোগ",
         r"ইনফিলট্রেট", r"নিউমোনিয়া"]),
    "lung_opacity": (
        [r"opacit", r"densit"],
        [r"অপাসিটি", r"অস্বচ্ছতা", r"ঘনত্ব"]),
    "atelectasis": (
        [r"atelecta"],
        [r"টেলেক", r"ফুসফুস চুপসে"]),
    "nodule_mass": (
        [r"nodul(e|es|ar opacit)", r"\bmass(es)?\b"],
        [r"নোডিউল", r"নডিউল", BN_START + r"গুটি", BN_START + r"পিণ্ড", BN_START + r"ম্যাস"]),
    "granuloma": (
        [r"granulom"],
        [r"গ্রানুলোম"]),
    "edema": (
        [r"edema"],
        [r"ইডিমা", r"শোথ", r"পানি জমা"]),
    "emphysema": (
        [r"emphysem", r"\bcopd\b", r"hyperinflat", r"hyperexpan"],
        [r"এমফাইসি", r"এম্ফাইসে", r"অতিস্ফীত", r"অতিপ্রসারিত", r"হাইপার\s?ইনফ্ল",
         r"হাইপার\s?এক্সপ", r"হাইপারফ্ল্যা"]),
    "degenerative_spine": (
        [r"degenerat", r"spondylo", r"osteophyt"],
        [r"ক্ষয়জনিত", r"ডিজেনারেটিভ", r"অস্থিবৃদ্ধি", r"অস্টিওফাইট", r"স্পন্ডাইলো"]),
    "scoliosis": (
        [r"scolio"],
        [r"স্কোলিও", r"মেরুদণ্ড বাঁকা"]),
    "fracture": (
        [r"fractur"],
        [r"ফ্র্যাকচার", BN_START + r"ভাঙা", BN_START + r"ভাংা", BN_START + r"ভাঙন"]),
    "calcification": (
        [r"calcifi", r"calcinosis"],
        [r"ক্যালসিফা", r"ক্যালসিফি"]),
}

EN_NEG = re.compile(r"\b(no|not|without|negative for|free of|clear of|absence of|absent|"
                    r"resolved|resolution of|rather than)\b")
# negation placed after the finding: "pneumothorax is not seen", "effusion has resolved"
EN_POSTNEG = re.compile(r"\b(is|are|was|were|has been|have been)?\s*(not|no longer)\s+"
                        r"(seen|identified|present|visualized|visible|evident|appreciated|"
                        r"demonstrated|noted|detected|apparent|definitely seen)\b|"
                        r"\b(has|have)\s+(resolved|cleared)\b|\bresolved\b|\bremoved\b")
EN_BREAK = re.compile(r"\b(but|however|although|though|except|with the exception of)\b|;|"
                      r",(?=\s*(there|which|and there)\b)")
BN_BREAK = re.compile(r"কিন্তু|তবে|;|তবুও|এবং(?=\s*(?:কোন|কোনো|কোনও)\b)")
BN_VERB = re.compile(r"(আছে|রয়েছে|দেখা যাচ্ছে|দেখা যায়|উপস্থিত|লক্ষ্য করা|পরিলক্ষিত|নোট করা)")
# a comma ends a statement if the words just before it complete one
BN_STATEMENT_END = re.compile(r"(আছে|রয়েছে|দেখা যাচ্ছে|দেখা যায়|স্বাভাবিক|বড়|প্রসারিত|পরিষ্কার|"
                              r"স্থিতিশীল|উপস্থিত|অক্ষত|সীমার মধ্যে)\s*$")
BN_GENITIVE = re.compile(r"(এর|\S+(র|ের))\s*$")
SENT = re.compile(r"[.!?।]+(?:\s|$)")


def nfc(s):
    return unicodedata.normalize("NFC", str(s or ""))


_EN = {k: [re.compile(p) for p in v[0]] for k, v in FINDINGS.items()}
_BN = {k: [re.compile(nfc(p)) for p in v[1]] for k, v in FINDINGS.items()}


def _clauses_en(sentence):
    out, last = [], 0
    for m in EN_BREAK.finditer(sentence):
        out.append(sentence[last:m.start()])
        last = m.end()
    out.append(sentence[last:])
    return [c for c in out if c.strip()]


def _clauses_bn(sentence):
    out = []
    parts, last = [], 0
    for m in BN_BREAK.finditer(sentence):
        parts.append(sentence[last:m.start()])
        last = m.end()
    parts.append(sentence[last:])
    for part in parts:
        # a comma starts a new clause if the text before it already has a predicate,
        # or the text after it starts a new negated list ("..., কোনো X নেই")
        pieces = part.split(",")
        cur = pieces[0]
        for nxt in pieces[1:]:
            if BN_STATEMENT_END.search(cur) or re.match(r"\s*(কোন|কোনো|কোনও)\b", nxt):
                out.append(cur)
                cur = nxt
            else:
                cur = cur + "," + nxt
        out.append(cur)
    return [c for c in out if c.strip()]


NOT_EXCLUDED = re.compile(r"বাদ দেওয়া (যায়|হয়|যাচ্ছে) না|উড়িয়ে দেওয়া (যায়|হয়) না")
BN_ANY = re.compile(r"(?<![\u0980-\u09FF])(কোন|কোনো|কোনও)(?![\u0980-\u09FF])")


def _neg_scopes_bn(clause):
    """(start, end) character spans negated in a Bengali clause. A negation word
    negates what comes before it in the clause."""
    scopes = []
    anys = [m.start() for m in BN_ANY.finditer(clause)]
    for n in _neg_positions_bn(clause):
        # start at "কোন" only if a statement ends before it ("X দেখা যাচ্ছে কোন Y ছাড়া");
        # in "X এর কোন প্রমাণ নেই" X is negated too
        # start the scope at "কোন" when a statement ends before it ("X দেখা যাচ্ছে কোন Y ছাড়া")
        # or it means "X without any Y" ("X কোন Y ছাড়া"); but "X এর কোন প্রমাণ নেই/ছাড়াই"
        # ("no evidence OF X") negates X too
        without = clause[n:].startswith("ছাড়া")
        before = [a for a in anys if a < n and not BN_GENITIVE.search(clause[:a])
                  and (without or BN_VERB.search(clause[:a]) or BN_STATEMENT_END.search(clause[:a]))]
        scopes.append((before[-1] if before else 0, n))
    return scopes


BN_GONE = re.compile(r"রেজোলিউশন|সমাধান হয়েছে|নিরাময়|মিলিয়ে গেছে|দূর হয়েছে|অপসারিত")


def _neg_positions_bn(clause):
    """Character offsets of negation words (and 'resolved' words)."""
    pos = [m.start() for m in re.finditer(r"[^\s,।.;:!?()\-]+", clause) if is_bn_negation(m.group())]
    return sorted(pos + [m.start() for m in BN_GONE.finditer(clause)])


def label(text, lang="en"):
    """Set of findings stated as present."""
    text = nfc(text).lower() if lang == "en" else nfc(text)
    text = text.replace("⟦R⟧", " ")
    present = set()
    for sent in SENT.split(text):
        if lang == "en":
            for clause in _clauses_en(sent):
                cues = [m.start() for m in EN_NEG.finditer(clause)]
                post = [m.start() for m in EN_POSTNEG.finditer(clause)]
                for name, pats in _EN.items():
                    for p in pats:
                        for m in p.finditer(clause):
                            if not any(c < m.start() for c in cues) and \
                                    not any(q > m.end() for q in post):
                                present.add(name)
        else:
            for clause in _clauses_bn(NOT_EXCLUDED.sub(" সম্ভাব্য ", sent)):
                scopes = _neg_scopes_bn(clause)
                low = clause.lower()
                # Bengali patterns, plus English ones for words the translation left in English
                for name in FINDINGS:
                    hits = [m.start() for p in _BN[name] for m in p.finditer(clause)]
                    hits += [m.start() for p in _EN[name] for m in p.finditer(low)]
                    if any(not any(a <= h < b for a, b in scopes) for h in hits):
                        present.add(name)
    return present


def mentioned(text, lang="en"):
    """Set of findings mentioned at all (present or negated)."""
    text = nfc(text).lower() if lang == "en" else nfc(text)
    if lang == "en":
        return {k for k, ps in _EN.items() if any(p.search(text) for p in ps)}
    return {k for k in FINDINGS if any(p.search(text) for p in _BN[k])
            or any(p.search(text.lower()) for p in _EN[k])}
