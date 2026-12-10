"""
dataset.py
==========
IU X-ray studies as (frontal + lateral image, report) pairs.

Images are decoded once, resized to 256x256 grey and kept in memory as
uint8 (about 0.4 GB for all 3,199 studies), so training epochs don't wait
on PNG decoding. Studies without a lateral view use the frontal twice.

No horizontal flips: flipping a chest X-ray swaps left and right, and the
reports name sides.
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from labeler import FINDINGS, label
from text import clean_report

FINDING_NAMES = list(FINDINGS)

CACHE_SIZE = 256
CROP = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TEXT_COL = {"en": "findings", "bn": "findings_bn"}


def image_paths(row, image_root=None):
    """(frontal, lateral) paths for one manifest row."""
    frontal = row["frontal_path"]
    if image_root:
        frontal = os.path.join(image_root, row["frontal_filename"])
    lats = [x for x in str(row.get("lateral_filenames", "") or "").split(";")
            if x and x != "nan"]
    lateral = os.path.join(os.path.dirname(frontal), lats[0]) if lats else frontal
    return frontal, lateral


def _load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((CACHE_SIZE, CACHE_SIZE),
                                                 Image.BILINEAR), dtype=np.uint8)


def load_images(df, image_root=None, workers=4):
    """All studies' two views -> uint8 array (N, 2, 256, 256)."""
    paths = [p for _, r in df.iterrows() for p in image_paths(r, image_root)]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images not found, e.g. {missing[0]}. "
                                "Pass --image-root to the images folder.")
    if workers > 1:
        with Pool(workers) as pool:
            arrs = pool.map(_load, paths, chunksize=32)
    else:
        arrs = [_load(p) for p in paths]
    return np.stack(arrs).reshape(len(df), 2, CACHE_SIZE, CACHE_SIZE)


def read_manifest(path, lang="en", text_col=None, only_accepted=True, keep_xxxx=True):
    """Manifest rows with a cleaned 'text' column; empty reports dropped.
    For Bengali, training uses only reports the translation checker accepted."""
    df = pd.read_csv(path)
    col = text_col or TEXT_COL[lang]
    if col not in df.columns:
        raise SystemExit(f"[ERROR] column '{col}' not in {path}")
    if lang == "bn" and only_accepted and "bn_status" in df.columns:
        df["bn_ok"] = df["bn_status"] == "accepted"
    else:
        df["bn_ok"] = True
    df["text"] = df[col].map(lambda t: clean_report(t, lang, keep_xxxx))
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df


class ReportDataset(Dataset):
    def __init__(self, df, images, vocab, max_len, train, lang="en"):
        self.df, self.images, self.vocab, self.max_len = df.reset_index(drop=True), images, vocab, max_len
        # finding labels of the reference report (labeler), for the finding head
        self.labels = torch.tensor([[float(f in label(t, lang)) for f in FINDING_NAMES]
                                    for t in self.df["text"]])
        aug = [v2.RandomCrop(CROP), v2.RandomRotation(5)] if train else [v2.CenterCrop(CROP)]
        self.tf = v2.Compose(aug + [v2.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = torch.from_numpy(self.images[i]).float().div_(255)        # (2, H, W)
        img = img.unsqueeze(1).expand(-1, 3, -1, -1)                       # (2, 3, H, W)
        img = torch.stack([self.tf(v) for v in img])                       # each view its own crop
        r = self.df.iloc[i]
        ids = torch.tensor(self.vocab.encode(r["text"], self.max_len))
        return img, ids, self.labels[i], r["uid"], r["text"]


def collate(batch, pad):
    imgs, ids, labels, uids, texts = zip(*batch)
    n = max(len(x) for x in ids)
    out = torch.full((len(ids), n), pad, dtype=torch.long)
    for i, x in enumerate(ids):
        out[i, :len(x)] = x
    return torch.stack(imgs), out, torch.stack(labels), list(uids), list(texts)
