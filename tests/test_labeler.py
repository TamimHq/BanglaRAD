"""
Tests for model/labeler.py and model/clinical_eval.py.

Run:  python tests/test_labeler.py
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))

import pandas as pd  # noqa: E402
from clinical_eval import compare  # noqa: E402
from labeler import label  # noqa: E402


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        raise SystemExit(1)


CASES = [
    ("en", "No pleural effusion or pneumothorax. Mild cardiomegaly.", {"cardiomegaly"}),
    ("en", "The heart is mildly enlarged. No focal consolidation, effusion, or pneumothorax.", {"cardiomegaly"}),
    ("en", "Lungs are clear without consolidation, there is a small left pleural effusion.", {"pleural_effusion"}),
    ("en", "Calcified granuloma in the right upper lobe. Degenerative changes of the spine.",
     {"granuloma", "calcification", "degenerative_spine"}),
    ("en", "No acute cardiopulmonary abnormality. Negative for pneumonia.", set()),
    ("en", "Opacity may represent atelectasis or pneumonia.", {"lung_opacity", "atelectasis", "airspace_disease"}),
    ("en", "Lungs are clear, without evidence of acute infiltrate or effusion.", set()),
    ("en", "Pneumothorax is not seen. Previously noted effusion has resolved.", set()),
    ("en", "The right-sided pneumothorax is no longer visualized.", set()),
    ("en", "Small pneumothorax is present. Cardiomegaly.", {"pneumothorax", "cardiomegaly"}),
    # from the full-corpus disagreements (Kaggle, 10 Dec)
    ("en", "No focal consolidation, suspicious pulmonary opacity, large pleural effusion, or "
           "pneumothorax is identified.", set()),
    ("en", "The lungs are grossly clear without focal pneumonic consolidation, large effusion or "
           "pneumothorax.", set()),
    ("en", "Considerations would include pericardial effusion or dilated cardiomyopathy.", set()),
    ("en", "Interval resolution of left effusion.", set()),
    ("bn", "কোন প্লুরাল ইফিউশন বা নিউমোথোরাক্স নেই। হালকা কার্ডিওমেগালি।", {"cardiomegaly"}),
    ("bn", "হৃদপিণ্ড বড়, কোনো ইফিউশন নেই।", {"cardiomegaly"}),
    ("bn", "কার্ডিওমেগালি আছে এবং কোনো ইফিউশন নেই।", {"cardiomegaly"}),
    ("bn", "ফোকাল কনসোলিডেশন, প্লুরাল ইফিউশন বা নিউমোথোরাক্স দেখা যায়নি।", set()),
    ("bn", "ইফিউশন ছাড়া কার্ডিওমেগালি আছে।", {"cardiomegaly"}),
    ("bn", "ডান উপরের খণ্ডে ক্যালসিফাইড গ্রানুলোমা। বক্ষীয় মেরুদণ্ডে ক্ষয়জনিত পরিবর্তন।",
     {"granuloma", "calcification", "degenerative_spine"}),
    ("bn", "কোনো তীব্র কার্ডিওপালমোনারি অস্বাভাবিকতা নেই।", set()),
    ("bn", "হৃদপিণ্ডের আকার স্বাভাবিক।", set()),                         # পিণ্ড inside হৃদপিণ্ড
    ("bn", "বাম ফুসফুসে একটি পিণ্ড আছে।", {"nodule_mass"}),
    ("bn", "প্লুরাল ইফিউশন এর কোন প্রমাণ নেই।", set()),               # "no evidence of X"
    ("bn", "এয়ারস্পেস ডিজিজ দেখা যাচ্ছে কোন প্লুরাল ইফিউশন ছাড়া।", {"airspace_disease"}),
    ("bn", "গুরুতর ক্ষয়জনিত পরিবর্তন কোন ভাঙা বা ডিসলোকেশন ছাড়াই।", {"degenerative_spine"}),
    ("bn", "হৃদপিণ্ড সামান্য প্রসারিত হয়।", {"cardiomegaly"}),
    ("bn", "স্থিতিশীল emphysematous ফুসফুস পরিবর্তন।", {"emphysema"}),     # English left in Bengali
    ("bn", "অ্যাডেনোপ্যাথি বা ম্যাস বাদ দেওয়া হয় না।", {"nodule_mass"}),  # "not excluded" = possible
    ("bn", "নিউমোথোরাক্স বা বড় প্লুরাল ইফিউশন এর কোন প্রমাণ নেই।", set()),      # বড় is not a verb
    ("bn", "ফুসফুস ফোকাল এয়ারস্পেস ডিজিজ এর কোনো প্রমাণ ছাড়াই পরিষ্কার।", set()),  # "no evidence of X"
    ("bn", "ফুসফুস স্বাভাবিকভাবে স্ফীত এবং ফোকাল এয়ারস্পেস ডিজিজ, প্লুরাল ইফিউশন বা "
           "নিউমোথোরাক্সের কোনো প্রমাণ নেই।", set()),
    ("bn", "ফুসফুস সামগ্রিকভাবে পরিষ্কার, ফোকাল নিউমোনিক কনসোলিডেশন, বড় ইফিউশন বা "
           "নিউমোথোরাক্স ছাড়া।", set()),
    ("bn", "কোন ফোকাল কনসোলিডেশন, বড় প্লুরাল ইফিউশন বা নিউমোথোরাক্স সনাক্ত করা হয়নি।", set()),
    ("bn", "বাম ইফিউশন এর অন্তর্বর্তী রেজোলিউশন।", set()),
    # model output has no commas (cleaned text)
    ("bn", "হৃদপিণ্ড বড় কোনো ইফিউশন নেই ।", {"cardiomegaly"}),
    ("bn", "ফুসফুস পরিষ্কার কোন ইফিউশন নেই ।", set()),
]


def test_cases():
    for lang, text, exp in CASES:
        got = label(text, lang)
        check(f"{lang}: {text[:55]} -> {sorted(got)}", got == exp)


def test_compare():
    ref = [{"cardiomegaly"}, set(), {"pleural_effusion"}, {"cardiomegaly", "granuloma"}]
    hyp = [{"cardiomegaly"}, {"cardiomegaly"}, set(), {"cardiomegaly"}]
    per, s = compare(ref, hyp)
    c = per.set_index("finding").loc["cardiomegaly"]
    check("per-finding counts", c.support == 2 and c.predicted == 3 and abs(c.precision - 2 / 3) < 1e-9)
    check("micro scores", abs(s["micro_precision"] - 2 / 3) < 1e-9 and abs(s["micro_recall"] - 0.5) < 1e-9)
    check("normal vs abnormal", abs(s["abnormal_recall"] - 2 / 3) < 1e-9)


def test_cli():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "pred.csv")
    pd.DataFrame({"reference": ["mild cardiomegaly . no effusion .", "the lungs are clear ."],
                  "generated": ["the heart is enlarged .", "no pneumothorax ."]}).to_csv(p, index=False)
    out = os.path.join(d, "ce.json")
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "model", "clinical_eval.py"),
                        "--pred", p, "--out", out], capture_output=True, text=True)
    print(r.stdout)
    check("clinical_eval runs and saves", r.returncode == 0 and os.path.isfile(out))
    check("perfect score on this toy case", "micro P/R/F1 1.000/1.000/1.000" in r.stdout)


if __name__ == "__main__":
    test_cases()
    test_compare()
    test_cli()
    print("\nall labeler tests passed")
