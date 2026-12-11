"""
predict.py
==========
Write a report for one chest X-ray study with a trained BanglaRAD model.

  python model/predict.py --model <run folder> --frontal frontal.png [--lateral lateral.png]

A run folder holds `best.pt` and `vocab.json`, as written by train.py (e.g.
/kaggle/working/runs/bn_head_s42) or downloaded from the model repository.
The language (English or Bengali) and the finding head come from the
checkpoint itself.

Prints the report, the findings the text states as present (labeler), and,
for finding-head models, the head's probability for each of the 14 findings.

Research prototype, not a medical device: outputs can be fluent and wrong.
"""
import argparse
import json
import os
import sys
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dataset import CACHE_SIZE, CROP, FINDING_NAMES, MEAN, STD  # noqa: E402
from labeler import label  # noqa: E402
from network import ReportGenerator  # noqa: E402
from text import SENT_END, Vocab  # noqa: E402

DISCLAIMER = ("Research prototype, not a medical device. Generated reports can be fluent and "
              "clinically wrong; they must not be used for diagnosis.")


@dataclass
class Bundle:
    model: ReportGenerator
    vocab: Vocab
    args: dict
    device: torch.device

    @property
    def lang(self):
        return self.args.get("lang", "en")

    @property
    def has_head(self):
        return bool(self.args.get("finding_head"))


def load(run_dir, device=None):
    """Model + vocabulary from a run folder (best.pt, vocab.json)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck_path, vocab_path = os.path.join(run_dir, "best.pt"), os.path.join(run_dir, "vocab.json")
    for p in (ck_path, vocab_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{p} not found: a run folder needs best.pt and vocab.json")
    # weights_only: a downloaded checkpoint cannot run code when it is loaded
    ck = torch.load(ck_path, map_location=device, weights_only=True)
    a = ck["args"]
    vocab = Vocab.load(vocab_path)
    model = ReportGenerator(len(vocab), vocab.pad, a["d_model"], a["layers"], a["heads"],
                            4 * a["d_model"], a["dropout"], a["max_len"], a["backbone"],
                            pretrained=False,
                            n_findings=len(FINDING_NAMES) if a.get("finding_head") else 0)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return Bundle(model, vocab, a, device)


def _grey256(img):
    """Path, PIL image or array -> 256x256 uint8 grey, as in training."""
    if isinstance(img, (str, os.PathLike)):
        img = Image.open(img)
    elif isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    return np.asarray(img.convert("L").resize((CACHE_SIZE, CACHE_SIZE), Image.BILINEAR),
                      dtype=np.uint8)


_TF = v2.Compose([v2.CenterCrop(CROP), v2.Normalize(MEAN, STD)])


def prepare(frontal, lateral=None):
    """Two views -> tensor (1, 2, 3, 224, 224). A missing lateral uses the frontal."""
    views = [_grey256(frontal), _grey256(lateral if lateral is not None else frontal)]
    x = torch.from_numpy(np.stack(views)).float().div_(255)            # (2, H, W)
    x = x.unsqueeze(1).expand(-1, 3, -1, -1)                            # (2, 3, H, W)
    return torch.stack([_TF(v) for v in x]).unsqueeze(0)


def readable(tokens_text, lang):
    """'the heart is normal . no effusion .' -> 'The heart is normal. No effusion.'"""
    end = SENT_END[lang]
    sents = [s.strip() for s in tokens_text.split(f" {end}") if s.strip(f" {end}")]
    if lang == "en":
        sents = [s[:1].upper() + s[1:] for s in sents]
        return " ".join(f"{s}." for s in sents)
    return " ".join(f"{s}।" for s in sents)


@torch.no_grad()
def predict(bundle, frontal, lateral=None, beam=None):
    """Report for one study. Returns a dict with the report, the findings it
    states, and the finding head's probabilities (finding-head models only)."""
    m, v, a = bundle.model, bundle.vocab, bundle.args
    x = prepare(frontal, lateral).to(bundle.device)
    out = m.generate(x, v.bos, v.eos, max_len=a.get("max_len", 60), beam=beam or a.get("beam", 3),
                     no_repeat_ngram=a.get("no_repeat_ngram", 3))[0]
    text = v.decode(out)
    res = {"language": "Bengali" if bundle.lang == "bn" else "English",
           "report": readable(text, bundle.lang),
           "report_tokens": text,
           "findings_in_report": sorted(label(text, bundle.lang)),
           "finding_probabilities": None,
           "disclaimer": DISCLAIMER}
    if bundle.has_head:
        _, logits = m.encode(x)
        p = torch.sigmoid(logits)[0].tolist()
        res["finding_probabilities"] = dict(sorted(zip(FINDING_NAMES, (round(q, 3) for q in p)),
                                                   key=lambda kv: -kv[1]))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="run folder with best.pt and vocab.json")
    ap.add_argument("--frontal", required=True)
    ap.add_argument("--lateral", default=None)
    ap.add_argument("--beam", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    a, _ = ap.parse_known_args()
    bundle = load(a.model, a.device)
    r = predict(bundle, a.frontal, a.lateral, a.beam)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return
    print(f"[{r['language']}] {r['report']}")
    print(f"\nFindings stated in the report: {', '.join(r['findings_in_report']) or 'none'}")
    if r["finding_probabilities"]:
        top = [f"{k} {v:.2f}" for k, v in r["finding_probabilities"].items() if v >= 0.3]
        print(f"Finding head, probability >= 0.30: {', '.join(top) or 'none'}")
    print(f"\n{DISCLAIMER}")


if __name__ == "__main__":
    main()
