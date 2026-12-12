# Training records, 3-seed experiment

Files from the Kaggle run that produced the reported results
(https://www.kaggle.com/code/tamimhaque1921549042/banglarad, code at commit 75b8bc0,
`scripts/run_stage_ab.sh`). Model weights are not here: the published seed-42
finding-head models are on https://huggingface.co/TamimHq/banglarad.

| File | What it holds |
|---|---|
| `<run>/args.json` | every training setting of the run |
| `<run>/log.csv` | loss and validation scores per epoch |
| `<run>/metrics.json` | chosen epoch and test scores |
| `<run>/clinical_gold98.json` | clinical scores on the 98 gold studies |
| `<run>/vocab.json` | the run's vocabulary |
| `<run>.log` | the full console output of the run |
| `paired_<lang>_s<seed>.json` | paired bootstrap, finding head vs baseline, per seed |
| `summary.csv` | one row per run (`../summary.txt` is the printed table) |

Test predictions of every run are in `../predictions/` (identical to the files
written by these runs).

Chosen epoch (of 40, combined CIDEr + clinical F1 selection, early stopping
after 10 epochs without improvement):

| Run | s42 | s43 | s44 |
|---|---|---|---|
| en base | 17 | 16 | 16 |
| en head | 35 | 36 | 27 |
| bn base | 12 | 37 | 21 |
| bn head | 37 | 19 | 24 |
