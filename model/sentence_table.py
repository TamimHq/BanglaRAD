"""
sentence_table.py
=================
C1 for the in-browser demo, without a translator in the browser. The English
model writes a limited set of sentences, so every sentence it writes on the
whole dataset is translated once, offline, by the corpus pipeline
(data/translate_reports.py), and the page swaps each English sentence for its
checked Bengali translation.

  # 1. the English model's report for every study (GPU)
  python model/sentence_table.py generate --model weights/en_head_s42 \
      --manifest /kaggle/working/iu_xray_processed/manifest.csv --out st/preds_all.csv
  # 2. unique sentences -> a manifest for the pipeline (+ comma-free translation memory)
  python model/sentence_table.py sentences --pred st/preds_all.csv --out-dir st
  # 3. translate (GPU)
  python data/translate_reports.py --manifest st/manifest_sentences.csv --tm st/tm_c1.csv \
      --out st/sentences_bn.csv --log st/sentences_attempts.csv
  # 4. the table for the page, and how well it covers new studies
  python model/sentence_table.py export --translations st/sentences_bn.csv --pred st/preds_all.csv \
      --gold results/gold_final/gold_test.csv \
      --references results/stage_ab_run2/predictions/bn_head_s42.csv --out-dir st

Coverage is measured honestly: a table built from train + validation studies
only is applied to the test studies, as the page meets new X-rays. The table
for the page then uses every split. Only translations that passed every check
go in; any other sentence stays in English on the page.
"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def sentence_keys(tokens):
    """'the heart is normal . no effusion .' -> ['the heart is normal', 'no effusion'],
    as web/banglarad.js splits the decoded text"""
    return [s.strip() for s in str(tokens).split(" .") if s.strip(" .")]


def readable(key):
    return key[:1].upper() + key[1:] + "."


def generate(a):
    import torch
    import predict as pr
    from dataset import image_paths
    b = pr.load(a.model, a.device)
    df = pd.read_csv(a.manifest)
    if a.limit:
        df = df.head(a.limit)
    rows, batch = [], []

    def flush():
        x = torch.cat([pr.prepare(f, l) for _, f, l in batch]).to(b.device)
        with torch.no_grad():
            outs = b.model.generate(x, b.vocab.bos, b.vocab.eos, max_len=b.args.get("max_len", 60),
                                    beam=b.args.get("beam", 3), no_repeat_ngram=b.args.get("no_repeat_ngram", 3))
        for (r, _, _), ids in zip(batch, outs):
            rows.append({"uid": r["uid"], "split": r["split"], "generated": b.vocab.decode(ids)})
        batch.clear()

    for i, (_, r) in enumerate(df.iterrows()):
        f, l = image_paths(r, a.image_root)
        batch.append((r, f, l))
        if len(batch) == a.batch:
            flush()
            print(f"  {i + 1}/{len(df)}", end="\r")
    if batch:
        flush()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"\n{len(rows)} reports -> {a.out}")


def sentences(a):
    d = pd.read_csv(a.pred, keep_default_na=False)
    keys = sorted({k for t in d["generated"] for k in sentence_keys(t) if "<unk>" not in k})
    os.makedirs(a.out_dir, exist_ok=True)
    pd.DataFrame({"uid": [f"s{i}" for i in range(len(keys))], "key": keys,
                  "findings": [readable(k) for k in keys], "impression": ""}) \
        .to_csv(os.path.join(a.out_dir, "manifest_sentences.csv"), index=False)
    tm = pd.read_csv(a.tm)
    tm["en_sentence"] = tm["en_sentence"].astype(str).str.replace(",", "", regex=False)
    tm.drop_duplicates("en_sentence").to_csv(os.path.join(a.out_dir, "tm_c1.csv"), index=False)
    n_unk = sum("<unk>" in k for t in d["generated"] for k in sentence_keys(t))
    print(f"{len(d)} reports -> {len(keys)} unique sentences to translate "
          f"({n_unk} sentence occurrences with <unk> left in English)")


def export(a):
    import random
    from clinical_eval import abnormal_f1, micro_f1
    from labeler import label
    from text import clean_report

    tr = pd.read_csv(a.translations, keep_default_na=False)
    if "key" not in tr.columns:                      # the pipeline normally carries it through
        idx = pd.read_csv(a.index or os.path.join(os.path.dirname(os.path.abspath(a.translations)),
                                                  "manifest_sentences.csv"), keep_default_na=False)
        tr = tr.merge(idx[["uid", "key"]], on="uid")
    ok = tr[tr["bn_status"] == "accepted"]
    pred = pd.read_csv(a.pred, keep_default_na=False)

    # which split first produced each sentence
    seen = {}
    for sp in ("train", "val", "test"):
        for t in pred.loc[pred["split"] == sp, "generated"]:
            for k in sentence_keys(t):
                seen.setdefault(k, set()).add(sp)
    trainval = {k for k, s in seen.items() if s & {"train", "val"}}
    table_all = dict(zip(ok["key"], ok["findings_bn"]))
    table_tv = {k: v for k, v in table_all.items() if k in trainval}

    test = pred[pred["split"] == "test"]
    occ = [k for t in test["generated"] for k in sentence_keys(t)]
    cov = sum(k in table_tv for k in occ) / max(len(occ), 1)
    full = sum(all(k in table_tv for k in sentence_keys(t)) for t in test["generated"]) / max(len(test), 1)

    def to_bn(tokens, table):
        return " ".join(table.get(k, readable(k)) for k in sentence_keys(tokens))

    res = {"sentences_translated": len(tr), "sentences_accepted": len(ok),
           "table_size_all_splits": len(table_all), "table_size_train_val": len(table_tv),
           "test_sentence_coverage": round(cov, 4), "test_reports_fully_covered": round(full, 4)}

    if a.gold and a.references:
        g = pd.read_csv(a.gold)
        gold = set(g.loc[g.get("gold_usable", 1) == 1, "uid"])
        ref = pd.read_csv(a.references, keep_default_na=False).set_index("uid")
        t = test[test["uid"].isin(gold)].set_index("uid").loc[sorted(gold & set(test["uid"]))]
        refs = [label(ref.loc[u, "reference"], "bn") for u in t.index]
        hyp = [label(clean_report(to_bn(x, table_tv), "bn"), "bn") for x in t["generated"]]
        res["gold_clinical_f1_train_val_table"] = round(micro_f1(refs, hyp), 4)
        res["gold_abnormal_f1_train_val_table"] = round(abnormal_f1(refs, hyp), 4)
        if a.compare:
            c = pd.read_csv(a.compare, keep_default_na=False).set_index("uid")
            same = sum(c.loc[u, "generated"] == t.loc[u, "generated"] for u in t.index if u in c.index)
            res["matches_saved_test_predictions"] = f"{same}/{len(t)}"
        rng = random.Random(0)
        k = len(refs)
        boots = sorted(micro_f1([refs[i] for i in s], [hyp[i] for i in s])
                       for s in ([rng.randrange(k) for _ in range(k)] for _ in range(2000)))
        res["gold_clinical_f1_ci95"] = [round(boots[50], 4), round(boots[1949], 4)]

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "sentences_bn.json"), "w", encoding="utf-8") as f:
        json.dump({"source": "en_head_s42 + data/translate_reports.py (accepted translations only)",
                   "table": table_all}, f, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(a.out_dir, "sentence_table_report.json"), "w") as f:
        json.dump(res, f, indent=1)
    size = os.path.getsize(os.path.join(a.out_dir, "sentences_bn.json")) / 1e3
    print(json.dumps(res, indent=1))
    print(f"table for the page: {len(table_all)} sentences, {size:.0f} kB -> {a.out_dir}/sentences_bn.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model", required=True)
    g.add_argument("--manifest", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--image-root", default=None)
    g.add_argument("--batch", type=int, default=32)
    g.add_argument("--device", default=None)
    g.add_argument("--limit", type=int, default=None)
    s = sub.add_parser("sentences")
    s.add_argument("--pred", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--tm", default=os.path.join(HERE, "..", "data", "lexicon", "translation_memory.csv"))
    e = sub.add_parser("export")
    e.add_argument("--translations", required=True)
    e.add_argument("--pred", required=True)
    e.add_argument("--out-dir", required=True)
    e.add_argument("--index", default=None, help="manifest_sentences.csv (default: next to --translations)")
    e.add_argument("--gold", default=None)
    e.add_argument("--references", default=None, help="bn predictions CSV whose 'reference' column holds the gold text")
    e.add_argument("--compare", default=None, help="saved English test predictions to check determinism")
    a = ap.parse_args()
    {"generate": generate, "sentences": sentences, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
