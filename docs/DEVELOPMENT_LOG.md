# BanglaRAD — development log

> The working log kept while building the project (status, resume steps, command history). The project overview is in the [main README](../README.md).


**Bengali chest X-ray radiology report generation — and a first step toward a Bangladeshi CXR benchmark.**

Automated radiology report generation has advanced rapidly in English, but no
system has been built for Bengali or validated on a Bangladeshi patient
population. BanglaRAD (1) builds a chest X-ray report generation system,
(2) adds a clinically-verified Bengali radiology layer, and (3) proposes an
evaluation protocol for clinical correctness in a low-resource language.

> ⚠️ Research prototype only — **not** a medical device and **not** for clinical
> use. See [DISCLAIMER.md](../DISCLAIMER.md).

---

## Project status

*Updated 11 Dec 2026. The stage names below are from the original plan; the plan changed as the work went (see each row).*

| Stage | Description | Status |
|---|---|---|
| Data prep | IU X-ray download, parse, patient-level split, manifest | ✅ working |
| Tag normalization | MeSH tags → canonical multi-label set (laterality as attribute) | ✅ working |
| Bengali corpus | MT + clinical lexicon + human verification | ✅ silver corpus final (run 4: 90.1% accepted); held-out error 11.2% (7.9% serious) |
| Gold test set | Clinician-corrected Bengali for ~100 test reports | ✅ 98 usable gold reports; MT serious-error rate 4.2% (clinician-measured) |
| Stage A (plan) | English baseline (DenseNet-121/CheXNet + LSTM) | ⏭️ skipped: went straight to the Transformer decoder; an LSTM baseline would add little |
| Stage B (plan) | English transformer decoder | ✅ done: two-view DenseNet-121 + 3-layer Transformer, with and without finding head, 3 seeds (called "Stage A" in [EVAL_NOTES](../results/EVAL_NOTES.md)) |
| Stage C2 | Bengali generation, direct | ✅ done: same model trained on the silver Bengali corpus, 3 seeds (called "Stage B" in EVAL_NOTES) |
| Stage C1 | Bengali generation, pipeline (English report → NLLB pipeline → Bengali) | ✅ done 12 Dec 2026: best Bengali system, clinical F1 0.224 vs 0.115 for C2 (P < 0.001); see [EVAL_NOTES](../results/EVAL_NOTES.md) |
| Evaluation | NLG metrics + Bengali clinical-efficacy labeler | ✅ done: BLEU/CIDEr, bilingual 14-finding labeler (MeSH micro F1 0.911), bootstrap CIs, pooled 3-seed paired test. Finding head: English clinical F1 0.132 → 0.250 (P = 0.002); Bengali 0.099 → 0.115 (P = 0.28) |
| Deployment | ~~FastAPI~~ in-browser demo + published weights | ✅ done: [static Space](https://huggingface.co/spaces/TamimHq/BanglaRAD) (ONNX Runtime Web, same reports as PyTorch), [weights](https://huggingface.co/TamimHq/banglarad), Colab demo, `model/predict.py` |
| Local data | Bangladeshi hospital collection (ethics + collaboration) | 🔶 in discussion |

## Dataset

**Primary:** IU X-ray (Open-i), via the Kaggle packaging
[`raddar/chest-xrays-indiana-university`](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university).
Full reports live in `indiana_reports.csv`; image↔view mapping in
`indiana_projections.csv`; PNGs in `images/images_normalized/`.

Key facts established so far (from `data/prepare_iu_xray.py` + `data/normalize_tags.py`):
- **3,199 studies** kept (frontal view present + non-empty findings).
- Split **2,239 / 320 / 640** (train/val/test), patient-level on `uid`, seed 42, no leakage.
- Avg findings length ~30 words (95th pct 57, 99th 76) → decoder `max_length` ≈ 100 (EN), ≈ 160 (BN).
- **36.4% normal** (by MeSH `normal` tag) — central class-imbalance / template-collapse problem.
- IU X-ray is an outpatient population: evaluable findings are **chronic/incidental**
  (cardiomegaly, degenerative spine, tortuous aorta…). Acute pathology
  (pneumonia, pneumothorax, edema) is rare — a core limitation and the main
  motivation for collecting local Bangladeshi data.

**Not used (for now):** MIMIC-CXR (needs PhysioNet credentialing — future work).

## Repo layout

```
banglarad/
├── data/
│   ├── prepare_iu_xray.py   # download→parse→patient-level split→manifest.csv
│   ├── normalize_tags.py    # MeSH tags→multi-label matrix; laterality as attribute
│   ├── translate_reports.py # EN→BN per sentence: memory, rewrite, cache, self-verifying retry loop
│   ├── mine_sentences.py    # most frequent sentences, to fill the translation memory
│   ├── gold_set.py          # clinician review workbook for the gold test set, and reading it back
│   └── lexicon/
│       ├── bn_radiology_terms.csv  # controlled EN→BN radiology lexicon (needs clinician sign-off)
│       └── translation_memory.csv  # verified EN→BN sentences, reused without the model
├── docs/
│   ├── project_pitch.md           # one-page pitch for a clinical collaborator
│   └── study_protocol_outline.md  # BMRC/NREC-format retrospective study outline
├── tests/
│   ├── test_translate_pipeline.py  # offline tests for the verifier and retry loop
│   ├── test_gold_set.py            # offline test: corpus → workbook → simulated review → gold
│   ├── test_stage_a.py             # model: cleaning, beam search, a CPU run that must learn a fake task
│   └── test_labeler.py             # finding labeler (English + Bengali negation) and clinical scores
├── results/
│   └── tag_normalization_v1_output.txt  # recorded run output
├── DISCLAIMER.md
├── requirements.txt
└── README.md
```

## How to run (Kaggle)

Add the dataset as Input, then:

```python
# Cell 1 — prepare manifest
%%writefile prepare_iu_xray.py
# (paste data/prepare_iu_xray.py)
```
```python
!python prepare_iu_xray.py --data-root /kaggle/input
```
```python
# Cell 2 — normalize tags
%%writefile normalize_tags.py
# (paste data/normalize_tags.py)
```
```python
!python normalize_tags.py
```

Outputs land in `/kaggle/working/iu_xray_processed/`
(`manifest.csv`, `labels.csv`, `label_vocab.csv`, `alias_map.csv`, `merge_report.csv`).
**Hit "Save Version"** so they persist across sessions.

## Next step

**Where we stopped (7 Dec 2026):** held-out evaluation done: 11.2% of accepted
sentences have a meaning error (95% CI 7.4–16.7%), 7.9% serious (AI-judged,
see `results/EVAL_NOTES.md`). Good enough for **silver** training data, not
for the test set. Plan: clinician-corrected **gold** test set.

**Resume here:**
1. Full corpus on Kaggle, then Save Version:
   ```
   python data/prepare_iu_xray.py --data-root /kaggle/input
   python data/translate_reports.py
   ```
2. Build the clinician workbook (100 test reports, half normal, half abnormal):
   ```
   python data/gold_set.py make
   ```
   → `gold_review_sheet.xlsx` (Instructions / Review / Reports sheets).
   One row per sentence; repeated sentences are judged once.
3. When it comes back, upload it as a Kaggle dataset and run
   ```
   python data/gold_set.py collect --sheet <path>/gold_review_sheet.xlsx
   ```
   → `gold_test.csv` (gold references), `gold_sentence_review.csv`, the
   clinician-measured error rate with CIs, and `gold_tm_candidates.csv` to
   merge into the translation memory.
4. ✅ Corpus runs 2–4 done (`--reuse`, lexicon additions, junk filter);
   run 4 is the silver training corpus. See `results/EVAL_NOTES.md`.
   Re-run recipe: `python data/translate_reports.py --reuse <previous>/manifest_bn_sentences.csv`
   (don't re-run `gold_set.py make`: the sheet with the clinician is the reference).
5. Clinician review of the lexicon and translation memory.
6. **Stage A — English baseline (image → report).** `model/`: two-view
   DenseNet-121 encoder (ImageNet weights) + 3-layer Transformer decoder, beam
   search (3) with trigram blocking. On Kaggle (GPU, after prep):
   ```
   pip install -q pycocoevalcap
   python model/train.py --lang en
   ```
   Writes `runs/stage_a_en/` (best.pt, log.csv, metrics.json,
   test_predictions.csv). Same script trains Bengali: `--lang bn`
   (accepted silver reports) and `--gold gold_test.csv` for clinician-verified
   test references.
7. **Clinical efficacy** (`model/labeler.py`, `model/clinical_eval.py`): the same
   14 findings labelled in English and Bengali, with negation; per-finding
   precision/recall/F1 of the generated report against the reference.
   Training prints these at the end; to score saved predictions or check the
   labeler itself:
   ```
   python model/clinical_eval.py --pred runs/stage_a_en/test_predictions.csv --lang en
   python model/clinical_eval.py --check-mesh iu_xray_processed/manifest.csv
   python model/clinical_eval.py --check-parallel <corpus>/manifest_bn.csv
   ```
8. **Finding head** (`--finding-head`): a classifier predicts the 14 labeler
   findings from the image (trained on labels of the reference reports) and
   feeds them to the decoder as 14 extra tokens. Experiment: baseline vs
   baseline + finding head, in English and Bengali, scored on the 98 gold
   studies.
   Kaggle notebook (pinned to the experiment commit): [`notebooks/banglarad_kaggle_train.ipynb`](../notebooks/banglarad_kaggle_train.ipynb).
   Development notebook on Kaggle (corpus building, first models): [BanglaRad1](https://www.kaggle.com/code/tamimhaque1921549042/notebookc8ae294b61).
   Final 3-seed experiment on Kaggle: [banglarad](https://www.kaggle.com/code/tamimhaque1921549042/banglarad); executed copy in `notebooks/runs/`.
   All four runs + summary table in one go (Kaggle, "Save & Run All"):
   `bash scripts/run_stage_ab.sh` → `/kaggle/working/runs/summary.txt`.

Tests (no GPU needed):
`python tests/test_translate_pipeline.py` and `python tests/test_gold_set.py`.

## Clinical collaboration

Local data collection (Islami Bank Hospital Mirpur as pilot, Continental as
scale-up) requires BMRC/NREC ethical clearance and a physician Principal
Investigator. See `docs/` for the pitch and protocol outline. All data must be
de-identified at source; identifiable data never leaves the hospital.
