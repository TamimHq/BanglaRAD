"""
metrics.py
==========
Standard report-generation scores (the COCO caption toolkit used by R2Gen
and most IU X-ray papers): BLEU-1..4, METEOR, ROUGE-L, CIDEr.

Texts are already cleaned and space-tokenised, so the toolkit's Java
tokeniser is skipped. METEOR needs Java and English resources; it is
reported for English only and skipped (None) where Java is missing.
"""
import shutil


def nlg_scores(refs, hyps, lang="en"):
    """refs, hyps: lists of cleaned strings in the same order."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    gts = {i: [r] for i, r in enumerate(refs)}
    res = {i: [h if h.strip() else "<empty>"] for i, h in enumerate(hyps)}
    out = {}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    for n, s in enumerate(bleu, 1):
        out[f"BLEU-{n}"] = float(s)
    out["METEOR"] = None
    if lang == "en" and shutil.which("java"):
        try:
            from pycocoevalcap.meteor.meteor import Meteor
            m = Meteor()
            out["METEOR"] = float(m.compute_score(gts, res)[0])
            del m
        except Exception as e:                     # Java present but METEOR failed
            print(f"[metrics] METEOR skipped: {e}")
    out["ROUGE-L"] = float(Rouge().compute_score(gts, res)[0])
    out["CIDEr"] = float(Cider().compute_score(gts, res)[0])
    return out


def format_scores(s):
    return "  ".join(f"{k} {v:.3f}" for k, v in s.items() if v is not None)
