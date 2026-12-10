"""
gold_set.py
===========
Build the clinician review workbook for the BanglaRAD gold test set, and read
the corrections back.

The machine-translated corpus (manifest_bn.csv) is SILVER: fine for training,
not trustworthy enough to score models on (~8% of sentences have a serious
meaning error in the held-out check). The GOLD set is a sample of TEST-split
reports whose Bengali a clinician has checked and corrected. All clinical
accuracy numbers in the paper are reported on the gold set.

Two commands:

  make     manifest_bn.csv  ->  gold_review_sheet.xlsx   (hand this to the clinician)
  collect  returned .xlsx   ->  gold_test.csv            (the gold references)
                               gold_sentence_review.csv  (every verdict, for analysis)
                               gold_tm_candidates.csv    (clinician-approved sentences
                                                          for translation_memory.csv)

The review is one row per sentence, grouped by report, so the clinician can
correct a single sentence without retyping the report. A sentence that has
already appeared earlier in the sheet is greyed out: leaving it blank reuses
the earlier verdict and correction, so "The lungs are clear." is judged once.

Usage on Kaggle (after translate_reports.py has finished):
  !python BanglaRAD/data/gold_set.py make
  !python BanglaRAD/data/gold_set.py collect --sheet /kaggle/input/<returned>/gold_review_sheet.xlsx
"""
import argparse
import math
import os
import re
import sys
import unicodedata

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import translate_reports as tr  # noqa: E402

DEFAULT_DIR = ("/kaggle/working/iu_xray_processed"
               if os.path.isdir("/kaggle/working") else "./iu_xray_processed")

SHEET_REVIEW = "Review"
SHEET_REPORTS = "Reports"
SHEET_GUIDE = "Instructions"
SHEET_FIXED = "_list_numbers"   # hidden: "1." "2." markers, needed only to rebuild reports

VERDICTS = ["Correct", "Minor fix", "Serious error", "Can't judge"]
SECTIONS = (("findings", "Findings"), ("impression", "Impression"))

# visible columns first, then hidden bookkeeping columns used by `collect`
COLS = [
    ("Report", 8), ("Section", 11), ("#", 4),
    ("English (original)", 48), ("Bengali (machine)", 48),
    ("Verdict", 14), ("Corrected Bengali", 48), ("Comment", 28), ("Note", 30),
    ("uid", 8), ("field", 10), ("sent_idx", 8), ("source", 8),
    ("auto_ok", 8), ("en_key", 20), ("first_row", 9), ("to_review", 9),
]
HIDDEN_FROM = "uid"


def nfc(s):
    return unicodedata.normalize("NFC", str(s or "")).strip()


BN_LETTER = re.compile(r"[\u0980-\u09FF]")


def cell(v):
    """Text for a sheet cell; empty for missing values."""
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else nfc(v)


def shown(r, field):
    """English section as the clinician sees it: XXXX where words were removed."""
    v = r.get(f"{field}_marked", r.get(field))
    return cell(v).replace(tr.REDACT, "XXXX")


def words_only(t):
    """Text without tokens that are only punctuation, for comparing a rebuilt
    section with the stored one (older corpora kept '. .' for empty sentences)."""
    return " ".join(w for w in str(t).split() if re.search(r"\w", w))


def is_normal(mesh):
    """IU X-ray tags a study 'normal' when no finding was coded."""
    return str(mesh or "").strip().lower() == "normal"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


# --------------------------------------------------------------------------- #
# make
# --------------------------------------------------------------------------- #
def load_sentence_map(path):
    """cache key -> final Bengali, from <manifest_bn>_sentences.csv."""
    if not os.path.isfile(path):
        sys.exit(f"[ERROR] not found: {path}\n"
                 "It is written next to manifest_bn.csv by translate_reports.py.")
    # read keys as plain text: pandas would otherwise turn sentences such as
    # "" or "null" into missing values and the lookup would fail
    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    return ({k: nfc(b) for k, b in zip(s["sentence"], s["bn"])},
            {k: int(o) if o.strip().isdigit() else "" for k, o in zip(s["sentence"], s["ok"])})


def choose_reports(df, n, normal_frac, seed):
    """Stratified sample: normal_frac normal studies, the rest abnormal,
    then shuffled together so the reviewer doesn't see all normals first."""
    norm = df[df["mesh"].map(is_normal)]
    abn = df[~df["mesh"].map(is_normal)]
    n_norm = min(len(norm), round(n * normal_frac))
    n_abn = min(len(abn), n - n_norm)
    pick = pd.concat([norm.sample(n_norm, random_state=seed),
                      abn.sample(n_abn, random_state=seed)])
    return pick.sample(frac=1.0, random_state=seed).reset_index(drop=True), n_norm, n_abn


def report_rows(r, tm, sent_bn, sent_ok):
    """One review row per sentence of one report. Falls back to a single
    whole-section row if the per-sentence rebuild doesn't match the stored
    translation (e.g. the translation memory changed after the run)."""
    rows, mismatched = [], []
    for field, label in SECTIONS:
        col = f"{field}_marked" if f"{field}_marked" in r.index else field
        text = r.get(col, "")
        text = "" if pd.isna(text) else str(text)
        stored = cell(r.get(f"{field}_bn"))
        segs = tr.segment_text(text, tm)
        parts = []
        for d in segs:
            if d["kind"] == "mt":
                d["bn"] = sent_bn.get(d["value"])
                d["auto_ok"] = sent_ok.get(d["value"], "")
            else:
                d["bn"] = nfc(d["value"])
                d["auto_ok"] = 1
            parts.append(d["bn"] or "")
        rebuilt = nfc(" ".join(p for p in parts if p))
        if segs and (words_only(rebuilt) != words_only(stored)
                     or any(d["bn"] is None for d in segs)):
            missing = [d["english"] for d in segs if d["bn"] is None]
            mismatched.append((field, missing, rebuilt, stored))
            shown = nfc(text.replace(tr.REDACT, "XXXX"))
            segs = [{"kind": "section", "shown": shown, "english": shown,
                     "bn": stored, "auto_ok": "", "redacted": int(tr.REDACT in text)}]
        for i, d in enumerate(segs, 1):
            rows.append({"uid": r["uid"], "field": field, "Section": label,
                         "#": i, "sent_idx": i, "source": d["kind"],
                         "English (original)": d["shown"],
                         "Bengali (machine)": d["bn"] or "",
                         "auto_ok": d["auto_ok"], "redacted": d["redacted"],
                         "en_key": tr.norm_sentence(d["english"])})
    return rows, mismatched


def write_workbook(path, review, fixed, reports, meta):
    from openpyxl import Workbook
    from openpyxl.formatting.rule import CellIsRule, FormulaRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    BN_FONT = "Nirmala UI"     # ships with Windows; Excel falls back elsewhere
    head_font = Font(bold=True, color="FFFFFF")
    head_fill = PatternFill("solid", fgColor="1F4E79")
    band_fill = PatternFill("solid", fgColor="F2F6FA")
    input_fill = PatternFill("solid", fgColor="FFFDE7")
    thin = Side(style="thin", color="D0D7DE")
    top_rule = Border(top=Side(style="medium", color="1F4E79"))
    wrap = Alignment(wrap_text=True, vertical="top")

    wb = Workbook()

    # ---------------- Instructions
    g = wb.active
    g.title = SHEET_GUIDE
    g.column_dimensions["A"].width = 24
    g.column_dimensions["B"].width = 100
    lines = [
        ("BanglaRAD — Bengali report review", None),
        ("", None),
        ("What this is", "Chest X-ray reports from the public IU X-ray dataset (Indiana University, "
         "USA; already de-identified) were machine-translated from English to Bengali. Please check "
         "each Bengali sentence against the English and correct it where needed. Your corrected "
         "version becomes the reference used to evaluate the AI model, so accuracy matters more "
         "than speed."),
        ("Where to work", "The 'Review' sheet. One row per sentence, grouped by report. The "
         "'Reports' sheet shows each full report if you want the context. Only edit the yellow "
         "columns: Verdict, Corrected Bengali, Comment."),
        ("", None),
        ("Verdict", "Pick one from the drop-down:"),
        ("   Correct", "Meaning and medical terms are right and the wording is acceptable. "
         "Leave 'Corrected Bengali' empty."),
        ("   Minor fix", "Meaning is right but the wording is awkward, unnatural, or uses an odd "
         "term. Type the improved sentence in 'Corrected Bengali'."),
        ("   Serious error", "The clinical meaning changed: a finding is missing or added, a "
         "negative became positive (or the reverse), the wrong side (right/left), the wrong organ "
         "or location, the wrong severity or size, or a wrong number. Type the correct sentence."),
        ("   Can't judge", "The English itself is unclear, usually because the anonymisation "
         "removed words (shown as XXXX). If you can still give a sensible translation, type it; "
         "do not guess the missing words."),
        ("", None),
        ("Style", "Write the way you would write a report for Bengali-speaking colleagues. Keep "
         "standard abbreviations (AP, PA, CT) as they are. If a term has no common Bengali form, "
         "use the English term in Bengali script or in English, whichever you would normally "
         "write, and use the same choice every time."),
        ("Grey rows", "A grey row repeats a sentence already seen higher up (the Note column "
         "says which row). Leave it blank to reuse that answer. Only fill it in if this report "
         "needs a different translation."),
        ("Comment", "Optional. Useful for 'this term should always be X' or anything you are "
         "unsure about."),
        ("Saving", "Keep the file as .xlsx and do not add, delete, or re-order rows or columns. "
         "You can stop and continue later."),
        ("", None),
        ("Progress", "=TEXT(COUNTIFS(Review!Q:Q,1,Review!F:F,\"?*\"),\"0\")&\" of \"&"
         "TEXT(COUNTIF(Review!Q:Q,1),\"0\")&\" sentences reviewed\""),
        ("", None),
        ("Sample", meta),
    ]
    for i, (a, b) in enumerate(lines, 1):
        g.cell(i, 1, a)
        if b is not None:
            g.cell(i, 2, b).alignment = Alignment(wrap_text=True, vertical="top")
        g.cell(i, 1).alignment = Alignment(vertical="top")
        if a and not a.startswith("   "):
            g.cell(i, 1).font = Font(bold=True)
    g["A1"].font = Font(bold=True, size=14, color="1F4E79")
    for i, (a, _) in enumerate(lines, 1):
        if a == "Progress":
            g.cell(i, 2).font = Font(bold=True, color="1F4E79")

    # ---------------- Review
    ws = wb.create_sheet(SHEET_REVIEW)
    names = [c for c, _ in COLS]
    for j, (name, width) in enumerate(COLS, 1):
        c = ws.cell(1, j, name)
        c.font, c.fill = head_font, head_fill
        c.alignment = Alignment(vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(j)].width = width
    hide_from = names.index(HIDDEN_FROM) + 1
    for j in range(hide_from, len(COLS) + 1):
        ws.column_dimensions[get_column_letter(j)].hidden = True

    col = {n: i + 1 for i, n in enumerate(names)}
    bn_cols = {col["Bengali (machine)"], col["Corrected Bengali"]}
    edit_cols = {col["Verdict"], col["Corrected Bengali"], col["Comment"]}
    prev_report = None
    for i, rec in enumerate(review.to_dict("records"), 2):
        band = rec["Report"] % 2 == 0
        repeat = rec["first_row"] != i
        for name in names:
            v = rec.get(name, "")
            c = ws.cell(i, col[name], None if (isinstance(v, float) and pd.isna(v)) else v)
            c.alignment = wrap
            c.border = Border(bottom=thin)
            if col[name] in edit_cols:
                c.fill = input_fill
            elif band:
                c.fill = band_fill
            if col[name] in bn_cols:
                c.font = Font(name=BN_FONT, size=12)
            if repeat and col[name] <= col["Bengali (machine)"]:
                c.font = Font(name=BN_FONT if col[name] in bn_cols else None,
                              color="9E9E9E", italic=True)
        if rec["Report"] != prev_report:
            for j in range(1, hide_from):
                ws.cell(i, j).border = top_rule
            prev_report = rec["Report"]
    last = len(review) + 1
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:{get_column_letter(hide_from - 1)}{last}"

    dv = DataValidation(type="list", formula1='"' + ",".join(VERDICTS) + '"',
                        allow_blank=True, showErrorMessage=True,
                        errorTitle="Verdict", error="Pick a verdict from the list.")
    ws.add_data_validation(dv)
    vcol = get_column_letter(col["Verdict"])
    dv.add(f"{vcol}2:{vcol}{last}")

    rng = f"{vcol}2:{vcol}{last}"
    for word, color in (("Correct", "C8E6C9"), ("Minor fix", "FFE0B2"),
                        ("Serious error", "FFCDD2"), ("Can't judge", "E0E0E0")):
        ws.conditional_formatting.add(rng, CellIsRule(
            operator="equal", formula=[f'"{word}"'], fill=PatternFill("solid", fgColor=color)))
    # a fix verdict with no corrected text: flag the empty cell
    ccol = get_column_letter(col["Corrected Bengali"])
    ws.conditional_formatting.add(f"{ccol}2:{ccol}{last}", FormulaRule(
        formula=[f'AND(OR(${vcol}2="Minor fix",${vcol}2="Serious error"),LEN(${ccol}2)=0)'],
        fill=PatternFill("solid", fgColor="FF8A80")))

    # ---------------- Reports (read-only context)
    rp = wb.create_sheet(SHEET_REPORTS)
    rcols = [("Report", 8), ("uid", 8), ("Normal study", 9),
             ("Findings (English)", 55), ("Findings (Bengali, machine)", 55),
             ("Impression (English)", 40), ("Impression (Bengali, machine)", 40)]
    for j, (name, width) in enumerate(rcols, 1):
        c = rp.cell(1, j, name)
        c.font, c.fill = head_font, head_fill
        c.alignment = Alignment(wrap_text=True)
        rp.column_dimensions[get_column_letter(j)].width = width
    for i, rec in enumerate(reports, 2):
        for j, (name, _) in enumerate(rcols, 1):
            c = rp.cell(i, j, rec[name])
            c.alignment = wrap
            if "Bengali" in name:
                c.font = Font(name=BN_FONT, size=12)
    rp.freeze_panes = "C2"
    rp.protection.sheet = True          # context only; no password

    # ---------------- list numbers (hidden; nothing to judge)
    fx = wb.create_sheet(SHEET_FIXED)
    fcols = ["uid", "field", "sent_idx", "Bengali (machine)"]
    fx.append(fcols)
    for rec in fixed.to_dict("records"):
        fx.append([rec[c] for c in fcols])
    fx.sheet_state = "hidden"

    wb.active = wb.index(ws)
    wb.save(path)


def cmd_make(a):
    manifest = a.manifest_bn
    if not os.path.isfile(manifest):
        sys.exit(f"[ERROR] not found: {manifest}\nRun translate_reports.py first.")
    sent_path = a.sentences or os.path.splitext(manifest)[0] + "_sentences.csv"
    df = pd.read_csv(manifest)
    for need in ("uid", "split", "mesh", "findings_bn"):
        if need not in df.columns:
            sys.exit(f"[ERROR] {manifest} has no '{need}' column.")
    tm = tr.load_tm(a.tm)
    sent_bn, sent_ok = load_sentence_map(sent_path)

    pool = df[df["split"] == a.split].copy()
    if a.only_accepted and "bn_status" in pool.columns:
        pool = pool[pool["bn_status"] == "accepted"]
    pick, n_norm, n_abn = choose_reports(pool, a.n, a.normal_frac, a.seed)

    rows, reports, n_fallback, details = [], [], 0, []
    for k, r in pick.iterrows():
        rr, mism = report_rows(r, tm, sent_bn, sent_ok)
        n_fallback += bool(mism)
        details += [(r["uid"],) + m for m in mism]
        for x in rr:
            x["Report"] = k + 1
        rows.extend(rr)
        reports.append({
            "Report": k + 1, "uid": r["uid"], "Normal study": "yes" if is_normal(r["mesh"]) else "no",
            "Findings (English)": shown(r, "findings"),
            "Findings (Bengali, machine)": cell(r.get("findings_bn")),
            "Impression (English)": shown(r, "impression"),
            "Impression (Bengali, machine)": cell(r.get("impression_bn")),
        })
    review = pd.DataFrame(rows)
    fixed = review[review["source"] == "rule"].reset_index(drop=True)
    review = review[review["source"] != "rule"].reset_index(drop=True)
    review["#"] = review.groupby(["Report", "field"]).cumcount() + 1

    # first occurrence of each English sentence (rule rows never need review)
    first = {}
    notes, firsts, to_review = [], [], []
    for i, rec in enumerate(review.to_dict("records"), 2):
        note = []
        if rec["en_key"] in first:
            fr, tr_flag = first[rec["en_key"]], 0
            note.append(f"Same as row {fr}: leave blank to reuse")
        else:
            first[rec["en_key"]] = fr = i
            tr_flag = 1
        if rec["redacted"]:
            note.append("Words removed by anonymisation (XXXX)")
        if rec["source"] == "section":
            note.append("Whole section: sentence split unavailable")
        notes.append("; ".join(note))
        firsts.append(fr)
        to_review.append(tr_flag)
    review["Note"], review["first_row"], review["to_review"] = notes, firsts, to_review
    review["Verdict"] = review["Corrected Bengali"] = review["Comment"] = ""

    n_rev = int(review["to_review"].sum())
    n_vis = len(review)
    meta = (f"{len(pick)} test-split reports ({n_norm} normal, {n_abn} abnormal), seed {a.seed}; "
            f"{n_vis} sentences, {n_rev} unique to review. Source: {os.path.basename(manifest)}.")
    out = a.out or os.path.join(os.path.dirname(manifest), "gold_review_sheet.xlsx")
    write_workbook(out, review, fixed, reports, meta)

    print(f"[pool] {len(pool)} '{a.split}' reports"
          + (" (accepted only)" if a.only_accepted else ""))
    print(f"[pick] {len(pick)} reports: {n_norm} normal, {n_abn} abnormal (seed {a.seed})")
    print(f"[rows] {n_vis} sentences, {n_rev} unique to review "
          f"({n_vis - n_rev} repeats reuse an earlier answer)")
    src = review.loc[review.to_review == 1, "source"].value_counts().to_dict()
    print(f"[source of unique sentences] {src}")
    print(f"[redacted] {int(review.loc[review.to_review == 1, 'redacted'].sum())} "
          "unique sentences have words removed by anonymisation")
    if n_fallback:
        print(f"[warn] {n_fallback} reports shown as whole sections: the stored translation "
              "didn't match a sentence-by-sentence rebuild (translation memory changed "
              "after the run?). Details:")
        for uid, field, missing, rebuilt, stored in details[:5]:
            print(f"  uid {uid} {field}: "
                  + (f"no translation found for {missing}" if missing else
                     f"\n    rebuilt: {rebuilt[:160]}\n    stored : {stored[:160]}"))
    print(f"[time] at ~20 s per unique sentence: about {n_rev * 20 / 3600:.1f} hours of review")
    print(f"[saved] {out}")


# --------------------------------------------------------------------------- #
# collect
# --------------------------------------------------------------------------- #
def cmd_collect(a):
    if not os.path.isfile(a.sheet):
        sys.exit(f"[ERROR] not found: {a.sheet}")
    rv = pd.read_excel(a.sheet, sheet_name=SHEET_REVIEW, dtype=str).fillna("")
    for name, _ in COLS:
        if name not in rv.columns:
            sys.exit(f"[ERROR] column '{name}' missing from the Review sheet; "
                     "columns must not be renamed or deleted.")
    rv["row"] = range(2, len(rv) + 2)
    rv["Verdict"] = rv["Verdict"].str.strip()
    rv["Corrected Bengali"] = rv["Corrected Bengali"].map(lambda t: re.sub(r"\s+", " ", nfc(t)))
    bad = sorted(set(rv["Verdict"]) - set(VERDICTS) - {""})
    if bad:
        sys.exit(f"[ERROR] unknown verdicts {bad}; use the drop-down values.")
    by_row = rv.set_index("row")

    final_v, final_bn, inherited, no_gold, notes = [], [], [], [], []
    for rec in rv.to_dict("records"):
        v, fix = rec["Verdict"], rec["Corrected Bengali"]
        inh = 0
        if not v and not fix and int(rec["first_row"]) != rec["row"]:
            src = by_row.loc[int(rec["first_row"])]
            v, fix, inh = src["Verdict"], nfc(src["Corrected Bengali"]), 1
        if fix and not v:
            v = "Minor fix"           # typed a correction but no verdict
        # a "correction" with no Bengali in it is a note from the reviewer
        # ("can't determine the correct Bangla translation"): there is no
        # gold sentence, and the machine one is known to be wrong
        ng = int(bool(fix) and not BN_LETTER.search(fix))
        notes.append(fix if ng else "")
        final_v.append(v)
        final_bn.append("" if ng else (fix or rec["Bengali (machine)"]))
        inherited.append(inh)
        no_gold.append(ng)
    rv["final_verdict"], rv["gold_bn"], rv["inherited"] = final_v, final_bn, inherited
    rv["no_gold"], rv["reviewer_note"] = no_gold, notes

    # gold references: rebuild each section in sentence order, putting the
    # list numbers back from the hidden sheet
    rv["sent_idx"] = rv["sent_idx"].astype(int)
    try:
        fx = pd.read_excel(a.sheet, sheet_name=SHEET_FIXED, dtype=str).fillna("")
        fx = fx.rename(columns={"Bengali (machine)": "gold_bn"})
        fx["sent_idx"] = fx["sent_idx"].astype(int)
    except ValueError:
        fx = pd.DataFrame(columns=["uid", "field", "sent_idx", "gold_bn"])
    parts = pd.concat([rv[["uid", "field", "sent_idx", "gold_bn"]], fx], ignore_index=True)
    gold = []
    for uid, g in rv.groupby("uid", sort=False):
        rec = {"uid": uid}
        for field, _ in SECTIONS:
            s = parts[(parts["uid"] == uid) & (parts["field"] == field)].sort_values("sent_idx")
            rec[f"{field}_gold_bn"] = " ".join(x for x in s["gold_bn"] if x).strip()
        rec["report_full_gold_bn"] = (rec["findings_gold_bn"] + " "
                                      + rec["impression_gold_bn"]).strip()
        judged = g
        rec["n_sentences"] = len(judged)
        rec["n_unreviewed"] = int((judged["final_verdict"] == "").sum())
        rec["n_minor"] = int((judged["final_verdict"] == "Minor fix").sum())
        rec["n_serious"] = int((judged["final_verdict"] == "Serious error").sum())
        rec["n_cant_judge"] = int((judged["final_verdict"] == "Can't judge").sum())
        rec["fully_reviewed"] = int(rec["n_unreviewed"] == 0)
        rec["n_no_gold"] = int(judged["no_gold"].sum())
        # usable as an evaluation reference only if every sentence has a gold version
        rec["gold_usable"] = int(rec["fully_reviewed"] and rec["n_no_gold"] == 0)
        gold.append(rec)
    gold = pd.DataFrame(gold)

    out_dir = a.out_dir or os.path.dirname(os.path.abspath(a.sheet))
    os.makedirs(out_dir, exist_ok=True)
    gold.to_csv(os.path.join(out_dir, "gold_test.csv"), index=False)
    keep = ["uid", "field", "sent_idx", "source", "auto_ok", "English (original)",
            "Bengali (machine)", "final_verdict", "gold_bn", "Comment", "reviewer_note",
            "no_gold", "inherited", "row"]
    rv[keep].to_csv(os.path.join(out_dir, "gold_sentence_review.csv"), index=False)

    # clinician-approved sentences -> translation-memory candidates
    uniq = rv[(rv["to_review"] == "1") & rv["final_verdict"].isin(["Correct", "Minor fix",
                                                                   "Serious error"])]
    uniq = uniq[~uniq["Note"].str.contains("anonymisation|Whole section") & (uniq["no_gold"] == 0)]
    tmc = pd.DataFrame({"en_sentence": uniq["English (original)"], "bn_sentence": uniq["gold_bn"],
                        "verified_by_clinician": 1, "notes": "from gold review"})
    tmc.to_csv(os.path.join(out_dir, "gold_tm_candidates.csv"), index=False)

    # ---------------- check the corrections themselves (typos happen: 8 mm -> ৪ mm)
    issues = []
    for rec in rv[(rv["to_review"] == "1")].to_dict("records"):
        v, typed = rec["final_verdict"], rec["Corrected Bengali"]
        en = rec["English (original)"].replace("XXXX", " ")
        found = []
        if v in ("Minor fix", "Serious error") and not typed:
            found.append("verdict says fix, but no corrected sentence typed")
        if typed and BN_LETTER.search(typed):
            if "?" in typed:
                found.append("marked unsure (?)")
            if tr.laterality_missing(en, typed):
                found.append("right/left in English, not in correction")
            if tr.missing_numbers(en, typed):
                found.append("number in English missing or different")
        if v == "":
            found.append("not reviewed")
        if found:
            issues.append((rec["row"], rec["English (original)"], typed or rec["Bengali (machine)"], found))
    pd.DataFrame([{"row": r, "english": e, "bengali": b, "issue": "; ".join(f)}
                  for r, e, b, f in issues]).to_csv(
        os.path.join(out_dir, "gold_followup.csv"), index=False)
    if issues:
        print(f"[check] {len(issues)} sentences to send back to the reviewer "
              "(also in gold_followup.csv):")
        for r, e, b, f in issues:
            print(f"  row {r}: {'; '.join(f)}\n     EN: {e}\n     BN: {b}")
        print()

    # ---------------- report: clinician-measured translation quality
    u = rv[(rv["to_review"] == "1")]
    judged = u[u["final_verdict"].isin(["Correct", "Minor fix", "Serious error"])]
    n = len(judged)
    print(f"[sheet] {len(rv)} rows, {len(u)} unique sentences; "
          f"{(u['final_verdict'] != '').sum()} reviewed, {(u['final_verdict'] == '').sum()} not yet")
    if n:
        print("\nUnique sentences (excluding 'Can't judge'):")
        for v in ("Correct", "Minor fix", "Serious error"):
            k = int((judged["final_verdict"] == v).sum())
            lo, hi = wilson(k, n)
            print(f"  {v:14s} {k:4d}/{n}  {100 * k / n:5.1f}%  (95% CI {100 * lo:.1f}-{100 * hi:.1f})")
        print("\nSerious-error rate by source:")
        for src, g in judged.groupby("source"):
            k = int((g["final_verdict"] == "Serious error").sum())
            lo, hi = wilson(k, len(g))
            print(f"  {src:8s} {k:3d}/{len(g):<4d} {100 * k / len(g):5.1f}%  "
                  f"(95% CI {100 * lo:.1f}-{100 * hi:.1f})")
        print("\nDid the automatic checker catch them? (model sentences only)")
        mt = judged[judged["source"] == "mt"]
        for ok, g in mt.groupby("auto_ok"):
            k = int((g["final_verdict"] == "Serious error").sum())
            name = {"1": "auto: accepted", "0": "auto: needs_review"}.get(str(ok), f"auto={ok}")
            print(f"  {name:20s} serious {k}/{len(g)}")
    full = gold[gold["fully_reviewed"] == 1]
    if len(full):
        k = int((full["n_serious"] > 0).sum())
        lo, hi = wilson(k, len(full))
        print(f"\nReports with >=1 serious error (machine version): {k}/{len(full)} "
              f"= {100 * k / len(full):.1f}% (95% CI {100 * lo:.1f}-{100 * hi:.1f})")
    ng = rv[(rv["no_gold"] == 1) & (rv["inherited"] == 0)]
    if len(ng):
        print(f"\n[no gold] {len(ng)} sentences where the reviewer gave no Bengali version:")
        for r in ng.to_dict("records"):
            print(f"  row {r['row']} (uid {r['uid']}): {r['English (original)']}\n"
                  f"     note: {r['reviewer_note']}")
        print("  Their reports are kept but marked gold_usable=0; evaluate on gold_usable=1.")
    print(f"\n[saved] {out_dir}/gold_test.csv  ({int(gold['fully_reviewed'].sum())}/{len(gold)} "
          f"reports fully reviewed, {int(gold['gold_usable'].sum())} usable as gold references)")
    print(f"[saved] {out_dir}/gold_sentence_review.csv")
    print(f"[saved] {out_dir}/gold_followup.csv  ({len(issues)} sentences)")
    print(f"[saved] {out_dir}/gold_tm_candidates.csv  ({len(tmc)} sentences; merge into "
          "data/lexicon/translation_memory.csv after a look)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="build the clinician review workbook")
    m.add_argument("--manifest-bn", default=os.path.join(DEFAULT_DIR, "manifest_bn.csv"))
    m.add_argument("--sentences", default=None,
                   help="default: <manifest_bn>_sentences.csv")
    m.add_argument("--tm", default=os.path.join(HERE, "lexicon", "translation_memory.csv"))
    m.add_argument("--split", default="test")
    m.add_argument("--n", type=int, default=100, help="number of reports")
    m.add_argument("--normal-frac", type=float, default=0.5)
    m.add_argument("--seed", type=int, default=42)
    m.add_argument("--only-accepted", action="store_true",
                   help="skip reports the checker sent to needs_review (biases the gold set; off by default)")
    m.add_argument("--out", default=None)
    c = sub.add_parser("collect", help="read the reviewed workbook back")
    c.add_argument("--sheet", required=True)
    c.add_argument("--out-dir", default=None)
    a, _ = ap.parse_known_args()
    (cmd_make if a.cmd == "make" else cmd_collect)(a)


if __name__ == "__main__":
    main()
