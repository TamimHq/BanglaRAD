"""
text.py
=======
Report cleaning and the word vocabulary, shared by English and Bengali.

Cleaning follows the usual IU X-ray recipe (R2Gen): lower-case, sentence ends
become their own token, other punctuation is dropped, so reports compare with
published numbers. Bengali gets the same treatment with "।" as the sentence
token; the corpus mixes "।" and " ." so both become "।".
"""
import json
import re
from collections import Counter

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIAL = [PAD, BOS, EOS, UNK]
SENT_END = {"en": ".", "bn": "।"}

_DECIMAL_SAFE_DOT = re.compile(r"(?<!\d)\.(?!\d)|\.(?=\s|$)")
_DROP = re.compile(r"[,;:()\[\]{}\"'`?!/\\*+=<>|~^_#&%$@\-–—]")
_REDACT = re.compile(r"⟦R⟧")
_LIST_MARKER = re.compile(r"(?:^|(?<=\s))[0-9০-৯]{1,2}\.(?=\s|$)")


def clean_report(text, lang="en", keep_xxxx=True):
    """Report text -> space-separated tokens, sentence ends kept as tokens."""
    t = str(text or "")
    if t.lower() == "nan":
        return ""
    t = _REDACT.sub(" xxxx " if keep_xxxx else " ", t).lower()
    if not keep_xxxx:
        t = re.sub(r"\bx{2,}\b", " ", t)
    end = SENT_END[lang]
    t = _LIST_MARKER.sub(" ", t)            # "1. " / "১. " list numbers
    t = t.replace("।", " . ")
    t = _DECIMAL_SAFE_DOT.sub(" . ", t)
    t = _DROP.sub(" ", t)
    toks = t.split()
    out = []
    for w in toks:
        w = end if w == "." else w
        if w == end and (not out or out[-1] == end):
            continue            # no empty or doubled sentences
        out.append(w)
    if out and out[-1] != end:
        out.append(end)
    return " ".join(out)


class Vocab:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad, self.bos, self.eos, self.unk = (self.stoi[s] for s in SPECIAL)

    @classmethod
    def build(cls, texts, min_freq=3):
        """Words seen at least min_freq times in the (training) texts."""
        c = Counter(w for t in texts for w in t.split())
        words = sorted((w for w, n in c.items() if n >= min_freq), key=lambda w: (-c[w], w))
        return cls(SPECIAL + words)

    def encode(self, text, max_len):
        """Tokens -> ids with <bos> ... <eos>; cut to max_len words."""
        ids = [self.stoi.get(w, self.unk) for w in text.split()][:max_len]
        return [self.bos] + ids + [self.eos]

    def decode(self, ids):
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos:
                break
            if i in (self.pad, self.bos):
                continue
            out.append(self.itos[i])
        return " ".join(out)

    def __len__(self):
        return len(self.itos)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))
