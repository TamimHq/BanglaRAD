# Notebooks

| Notebook | What it does |
| --- | --- |
| [`banglarad_kaggle_train.ipynb`](banglarad_kaggle_train.ipynb) | Trains and evaluates the English and Bengali models (baseline and finding head, 3 seeds) on Kaggle and writes the summary table. Code pinned to one commit. |

**Evidence of the runs**

- Development notebook on Kaggle (Bengali corpus translation runs 1–4, gold-set sheet, first models and debugging):
  [BanglaRad1](https://www.kaggle.com/code/tamimhaque1921549042/notebookc8ae294b61). Outputs exist only for its saved versions;
  interactive sessions were not kept, so `results/` is the record for that phase.
- Experiment notebook on Kaggle (final 3-seed results): *link added after the run*
- Executed copy with outputs: `runs/` (added after each run)
- Logs and summaries: [`../results/`](../results/)

Model checkpoints (`best.pt`, about 85 MB each) are not stored in git; they stay in the
Kaggle version's outputs.
