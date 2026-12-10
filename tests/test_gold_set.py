"""
Offline test for data/gold_set.py: fake corpus -> review workbook ->
simulated clinician edits -> collect.

Run:  python tests/test_gold_set.py
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
sys.path.insert(0, DATA)

import pandas as pd  # noqa: E402
import translate_reports as tr  # noqa: E402
import gold_set as gs  # noqa: E402

LEX = os.path.join(DATA, "lexicon", "bn_radiology_terms.csv")
TM = os.path.join(DATA, "lexicon", "translation_memory.csv")


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        raise SystemExit(1)


def fake_translate(texts, gen):
    out = []
    for t in texts:
        ph = " ".join(f"__T{p}__" for p in tr.PH_RE.findall(t))
        neg = any(w in t.lower().split() for w in ("no", "not", "without"))
        out.append((ph + (" নেই।" if neg else " দেখা যাচ্ছে।")).strip())
    return out


def build_corpus(d):
    R = tr.REDACT
    rows = []
    findings = [
        ("The lungs are clear. No pneumothorax.", "normal"),
        ("Heart size is normal. . No focal consolidation.", "normal"),
        ("The lungs are clear. There is a right lower lobe nodule.", "Nodule/lung/base/right"),
        (f"The {R} are intact. Mild cardiomegaly.", "Cardiomegaly/mild"),
        ("1. Small left pleural effusion. 2. No pneumothorax.", "Pleural Effusion/left/small"),
        ("Stable cardiomediastinal silhouette. Mild cardiomegaly.", "Cardiomegaly/mild"),
        ("Heart size is normal. The lungs are clear.", "normal"),
        ("Low lung volumes. Bibasilar atelectasis.", "Lung/hypoinflation;Atelectasis"),
    ]
    for i, (f, mesh) in enumerate(findings, 1):
        rows.append({"uid": i, "split": "test", "mesh": mesh,
                     "findings": f.replace(R, " ").replace("  ", " "),
                     "findings_marked": f, "impression": "No acute disease.",
                     "impression_marked": "No acute disease."})
    rows.append({"uid": 99, "split": "train", "mesh": "normal", "findings": "Clear.",
                 "findings_marked": "Clear.", "impression": "", "impression_marked": ""})
    df = pd.DataFrame(rows)

    mask = tr.load_lexicon(LEX, tr.MASK_CATEGORIES)
    rep = tr.load_lexicon(LEX, tr.REPAIR_CATEGORIES)
    tm = tr.load_tm(TM)
    cache, log = {}, []
    rf = tr.translate_field(df["findings_marked"].tolist(), df["uid"].tolist(), "findings",
                            mask, rep, fake_translate, tr.STRATEGIES, 0.10, log, tm=tm, cache=cache)
    ri = tr.translate_field(df["impression_marked"].fillna("").tolist(), df["uid"].tolist(),
                            "impression", mask, rep, fake_translate, tr.STRATEGIES, 0.10, log,
                            tm=tm, cache=cache)
    # older corpora kept "। ." junk for punctuation-only sentences; the gold
    # sheet must still match them
    df["findings_bn"] = [r["text"] + (" . ." if r["text"] else "") for r in rf]
    df["impression_bn"] = [r["text"] for r in ri]
    df["bn_status"] = ["accepted" if f["ok"] and i["ok"] else "needs_review"
                       for f, i in zip(rf, ri)]
    man = os.path.join(d, "manifest_bn.csv")
    df.to_csv(man, index=False)
    pd.DataFrame([{"sentence": k, "bn": r["text"], "ok": int(r["ok"])}
                  for k, r in cache.items()]).to_csv(
        os.path.join(d, "manifest_bn_sentences.csv"), index=False)
    return man, df


def run(*args):
    p = subprocess.run([sys.executable, os.path.join(DATA, "gold_set.py"), *args],
                       capture_output=True, text=True)
    print(p.stdout)
    if p.returncode:
        print(p.stderr)
    return p


def main():
    d = tempfile.mkdtemp()
    man, df = build_corpus(d)
    sheet = os.path.join(d, "sheet.xlsx")
    p = run("make", "--manifest-bn", man, "--n", "8", "--out", sheet)
    check("make runs", p.returncode == 0 and os.path.isfile(sheet))
    check("no whole-section fallback", "[warn]" not in p.stdout)

    from openpyxl import load_workbook
    wb = load_workbook(sheet)
    check("sheets", wb.sheetnames == [gs.SHEET_GUIDE, gs.SHEET_REVIEW, gs.SHEET_REPORTS,
                                      gs.SHEET_FIXED])
    check("list-number sheet hidden", wb[gs.SHEET_FIXED].sheet_state == "hidden")
    ws = wb[gs.SHEET_REVIEW]
    head = [c.value for c in ws[1]]
    col = {h: i for i, h in enumerate(head)}
    rows = [[c.value for c in r] for r in ws.iter_rows(min_row=2)]
    uids = {r[col["uid"]] for r in rows}
    check("8 reports, test split only", len(uids) == 8 and 99 not in uids)
    check("verdict drop-down present", len(ws.data_validations.dataValidation) == 1)
    check("bookkeeping columns hidden", ws.column_dimensions["J"].hidden)

    check("no punctuation-only sentences", not any(
        not any(ch.isalnum() for ch in str(r[col["English (original)"]])) for r in rows))

    repeats = [r for r in rows if r[col["Note"]] and "Same as row" in r[col["Note"]]]
    check("repeated sentences point to first row", len(repeats) > 0)
    red = [r for r in rows if r[col["Note"]] and "anonymisation" in r[col["Note"]]]
    if 4 in uids:
        check("redacted sentence shows XXXX", red and "XXXX" in red[0][col["English (original)"]])
    check("no list numbers on the Review sheet",
          not any(r[col["source"]] == "rule" for r in rows))
    check("numbering skips list numbers",
          all(r[col["#"]] == r2 for r, r2 in zip(
              rows, pd.DataFrame(rows, columns=head).groupby(["Report", "field"]).cumcount() + 1)))

    # --- simulate the clinician
    firsts = [i for i, r in enumerate(rows, 2) if r[col["to_review"]] == 1]
    target_first = firsts[0]
    en_target = rows[target_first - 2][col["en_key"]]
    for i in firsts:
        cell = ws.cell(i, col["Verdict"] + 1)
        cell.value = "Correct"
    ws.cell(target_first, col["Verdict"] + 1).value = "Serious error"
    ws.cell(target_first, col["Corrected Bengali"] + 1).value = "সংশোধিত বাক্য।"
    # a correction typed without a verdict
    ws.cell(firsts[1], col["Verdict"] + 1).value = None
    ws.cell(firsts[1], col["Corrected Bengali"] + 1).value = "আরেকটি সংশোধন।"
    wb.save(sheet)

    p = run("collect", "--sheet", sheet, "--out-dir", d)
    check("collect runs", p.returncode == 0)
    gold = pd.read_csv(os.path.join(d, "gold_test.csv"))
    sent = pd.read_csv(os.path.join(d, "gold_sentence_review.csv"))
    check("gold has one row per report", len(gold) == 8)
    check("all reports fully reviewed", gold["fully_reviewed"].sum() == 8)
    same = sent[sent["English (original)"].map(tr.norm_sentence) == en_target]
    check("repeat rows inherit the correction",
          (same["gold_bn"] == "সংশোধিত বাক্য।").all() and same["inherited"].sum() == len(same) - 1)
    check("serious count propagates to every report with that sentence",
          gold["n_serious"].sum() == len(same))
    check("correction without verdict counts as minor fix",
          (sent["final_verdict"] == "Minor fix").sum() >= 1)
    check("gold text contains the correction",
          gold["report_full_gold_bn"].str.contains("সংশোধিত বাক্য।").sum() == len(same))
    if 5 in uids:
        imp = gold.loc[gold.uid == 5, "findings_gold_bn"].iloc[0]
        check("list numbers restored in order", imp.startswith("১.") and "২." in imp)
    tmc = pd.read_csv(os.path.join(d, "gold_tm_candidates.csv"))
    check("TM candidates exclude anonymised sentences",
          not tmc["en_sentence"].str.contains("XXXX").any())
    check("collect prints CI", "95% CI" in p.stdout)

    # reviewer slips are sent back: a fix verdict with nothing typed, a
    # correction marked unsure, a number typed wrong (8 mm -> ৪)
    ws.cell(firsts[3], col["Verdict"] + 1).value = "Serious error"
    ws.cell(firsts[4], col["Verdict"] + 1).value = "Minor fix"
    ws.cell(firsts[4], col["Corrected Bengali"] + 1).value = "??অনিশ্চিত।"
    wb.save(sheet)
    run("collect", "--sheet", sheet, "--out-dir", d)
    fu = pd.read_csv(os.path.join(d, "gold_followup.csv"))
    check("fix verdict without a correction sent back",
          fu["issue"].str.contains("no corrected sentence").any())
    check("unsure correction sent back", fu["issue"].str.contains("unsure").any())
    check("wrong number caught", gs.tr.missing_numbers("A nodule measuring 8 mm.", "৪ মি.মি নোডিউল।")
          and not gs.tr.missing_numbers("A nodule measuring 8 mm.", "৮ মি.মি নোডিউল।"))

    # a reviewer note typed in English instead of a Bengali correction
    ws.cell(firsts[5], col["Verdict"] + 1).value = "Serious error"
    ws.cell(firsts[5], col["Corrected Bengali"] + 1).value = "can't determine the correct Bangla translation"
    wb.save(sheet)
    p = run("collect", "--sheet", sheet, "--out-dir", d)
    gold = pd.read_csv(os.path.join(d, "gold_test.csv"))
    sent = pd.read_csv(os.path.join(d, "gold_sentence_review.csv"), keep_default_na=False)
    check("English note not used as gold text",
          not gold["report_full_gold_bn"].fillna("").str.contains("determine").any())
    check("its report marked not usable", (gold["gold_usable"] == 0).sum() >= 1)
    check("note kept for the record", sent["reviewer_note"].str.contains("determine").any())
    tmc = pd.read_csv(os.path.join(d, "gold_tm_candidates.csv"))
    check("note not offered to the translation memory",
          not tmc["bn_sentence"].astype(str).str.contains("determine").any())

    # an invalid verdict is rejected
    ws.cell(firsts[2], col["Verdict"] + 1).value = "Looks fine"
    wb.save(sheet)
    p = run("collect", "--sheet", sheet, "--out-dir", d)
    check("unknown verdict rejected", p.returncode != 0)
    # keys pandas would read as missing values must survive the CSV round trip
    kp = os.path.join(d, "keys.csv")
    pd.DataFrame({"sentence": ["", "null", "n/a", "nan"], "bn": [". .", "a", "b", "c"],
                  "ok": [1, 1, 0, 1]}).to_csv(kp, index=False)
    bn, ok = gs.load_sentence_map(kp)
    check("empty / null / n/a / nan sentence keys kept",
          bn.get("") == ". ." and bn.get("null") == "a" and ok.get("n/a") == 0)
    print("\nall gold-set tests passed")


if __name__ == "__main__":
    main()
