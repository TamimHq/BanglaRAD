# Notebooks

| Notebook | What it does |
| --- | --- |
| [`banglarad-development-bengali-corpus-and-first-models.ipynb`](banglarad-development-bengali-corpus-and-first-models.ipynb) | The development notebook as run on Kaggle, with its outputs: data preparation, translation trials (rows 0–399, 600M vs 1.3B model, held-out sample), the full corpus runs 1–4, the gold-set review sheet, the first English and Bengali models and the labeler checks. Kept unedited as a record; cells show the work in the order it happened. |
| [`banglarad_kaggle_train.ipynb`](banglarad_kaggle_train.ipynb) | Trains and evaluates the English and Bengali models (baseline and finding head, 3 seeds) on Kaggle and writes the summary table. Code pinned to one commit. |

**Evidence of the runs**

- Development notebook on Kaggle (Bengali corpus translation runs 1–4, gold-set sheet, first models and debugging):
  [BanglaRad1](https://www.kaggle.com/code/tamimhaque1921549042/notebookc8ae294b61). Outputs exist only for its saved versions;
  interactive sessions were not kept, so `results/` is the record for that phase.
- Experiment notebook on Kaggle (final 3-seed results, 11 Dec 2026): [banglarad](https://www.kaggle.com/code/tamimhaque1921549042/banglarad)
- Executed copy with outputs: [`runs/banglarad_experiment_3seeds_executed.ipynb`](runs/banglarad_experiment_3seeds_executed.ipynb) (summary also in [`../results/stage_ab_run2/`](../results/stage_ab_run2/))
- Logs and summaries: [`../results/`](../results/)

Model checkpoints (`best.pt`, about 85 MB each) are not stored in git; they stay in the
Kaggle version's outputs.
- **Try the trained models:** [`try_banglarad_colab.ipynb`](try_banglarad_colab.ipynb) — Colab demo, downloads the published weights from Hugging Face.
- **Stage C1 (translate the English model's reports):** [`banglarad_c1_kaggle.ipynb`](banglarad_c1_kaggle.ipynb) — Kaggle GPU, no training, about 15 minutes.
- **Sentence table for the demo (C1 in the browser):** [`banglarad_sentence_table_kaggle.ipynb`](banglarad_sentence_table_kaggle.ipynb) — Kaggle GPU + IU X-ray input, about 25 minutes.
