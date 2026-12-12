"""
Offline test for model/sentence_table.py (C1 in the browser through a sentence table):
a tiny model writes reports for every study (batched = one by one), the unique
sentences go through the translation pipeline (NLLB replaced by a stand-in), and
the export builds the page's table and the coverage report.

Run:  python tests/test_sentence_table.py
"""
import os, sys, subprocess, tempfile, json, contextlib, io
import pandas as pd
R=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0]=[R+"/tests", R+"/model", R+"/data"]
from test_stage_a import make_fake_corpus, run_train
d=tempfile.mkdtemp(); make_fake_corpus(d, n=48)
p,_=run_train(d,"en",["--epochs","20","--patience","20","--min-epochs","1","--lr-enc","3e-3","--lr-dec","3e-3","--dropout","0","--label-smoothing","0","--finding-head","--out",f"{d}/en"])
assert p.returncode==0
run=lambda *x: subprocess.run([sys.executable, R+"/model/sentence_table.py", *x], capture_output=True, text=True)
r=run("generate","--model",f"{d}/en","--manifest",f"{d}/manifest.csv","--out",f"{d}/st/preds_all.csv","--batch","8"); print(r.stdout[-300:], r.stderr[-800:])
pa=pd.read_csv(f"{d}/st/preds_all.csv"); print(pa.groupby("split").size().to_dict(), pa.generated.head(3).tolist())
# determinism vs predict.py on one study
import predict as pr
b=pr.load(f"{d}/en","cpu"); m=pd.read_csv(f"{d}/manifest.csv")
from dataset import image_paths
same=sum(b.vocab.decode(b.model.generate(pr.prepare(*image_paths(r)),b.vocab.bos,b.vocab.eos,max_len=60,beam=3,no_repeat_ngram=3)[0])==g for (_,r),g in zip(m.iterrows(),pa.generated))
print("batch vs single predictions identical:", same, "/", len(m)); assert same == len(m)
r=run("sentences","--pred",f"{d}/st/preds_all.csv","--out-dir",f"{d}/st"); print(r.stdout, r.stderr[-500:])
import translate_reports as trp
trp.build_translator=lambda *a,**k:(lambda texts,kw:["হৃদপিণ্ড বড়।" if t else "" for t in texts], lambda texts:["The heart is large." for _ in texts])
sys.argv=["x","--manifest",f"{d}/st/manifest_sentences.csv","--tm",f"{d}/st/tm_c1.csv","--out",f"{d}/st/sentences_bn.csv","--log",f"{d}/st/log.csv","--device","cpu","--show-review","0"]
with contextlib.redirect_stdout(io.StringIO()): trp.main()
r=run("export","--translations",f"{d}/st/sentences_bn.csv","--pred",f"{d}/st/preds_all.csv","--out-dir",f"{d}/st"); print(r.stdout, r.stderr[-800:])
t=json.load(open(f"{d}/st/sentences_bn.json"))["table"]; print(t)
rep=json.load(open(f"{d}/st/sentence_table_report.json"))
assert t and all("<unk>" not in k for k in t) and 0 <= rep["test_sentence_coverage"] <= 1
print("\nall sentence-table tests passed")
