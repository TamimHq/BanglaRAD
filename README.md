# BanglaRAD

**Bengali chest X-ray radiology report generation — and a first step toward a Bangladeshi CXR benchmark.**

Automated radiology report generation has advanced rapidly in English, but no
system has been built for Bengali or validated on a Bangladeshi patient
population. BanglaRAD (1) builds a chest X-ray report generation system,
(2) adds a clinically-verified Bengali radiology layer, and (3) proposes an
evaluation protocol for clinical correctness in a low-resource language.

> ⚠️ Research prototype only — **not** a medical device and **not** for clinical
> use. See [DISCLAIMER.md](DISCLAIMER.md).

---

## Project status

| Stage | Description | Status |
|---|---|---|
| Data prep | IU X-ray download, parse, patient-level split, manifest | ✅ working |
| Tag normalization | MeSH tags → canonical multi-label set (laterality as attribute) | ✅ working |
| Bengali corpus | MT + clinical lexicon + human verification | 🔵 pipeline validated on rows 0–399; held-out eval next |
| Stage A | English baseline (DenseNet-121/CheXNet + LSTM) | ⬜ not started |
| Stage B | English transformer decoder | ⬜ not started |
| Stage C | Bengali generation (C1 pipeline / C2 direct) | ⬜ not started |
| Evaluation | NLG metrics + Bengali clinical-efficacy labeler | ⬜ not started |
| Deployment | FastAPI + demo (Hugging Face Space) | ⬜ not started |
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
│   └── lexicon/
│       ├── bn_radiology_terms.csv  # controlled EN→BN radiology lexicon (needs clinician sign-off)
│       └── translation_memory.csv  # verified EN→BN sentences, reused without the model
├── docs/
│   ├── project_pitch.md           # one-page pitch for a clinical collaborator
│   └── study_protocol_outline.md  # BMRC/NREC-format retrospective study outline
├── tests/
│   └── test_translate_pipeline.py  # offline tests for the verifier and retry loop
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

**Where we stopped (7 Dec 2026):** the translation pipeline is built and tested
(137 offline tests). Model choice settled: NLLB-200-distilled-600M (the 1.3B
made more meaning errors; see `results/EVAL_NOTES.md`). On rows 300–399,
accepted meaning errors fell from 15.4% to 3.1%, but that set was used for
tuning, so the true error rate is still unmeasured.

**Resume here:**
1. Held-out evaluation on rows never used during development:
   ```
   python data/prepare_iu_xray.py --data-root /kaggle/input
   python data/translate_reports.py --offset 2500 --limit 200 --out /kaggle/working/iu_xray_processed/heldout.csv
   ```
   Judge a random sample of `heldout_sentences.csv` with the criteria in
   `results/EVAL_NOTES.md` → the reportable error rate.
2. If the rate is acceptable, run the full corpus (all 3,199 reports) and
   Save Version on Kaggle.
3. Clinician review of the lexicon, translation memory and a stratified
   sample of translations.
4. Then: Bengali clinical-efficacy labeler and the Stage A English baseline.

Tests: `python tests/test_translate_pipeline.py` (no GPU needed).

## Clinical collaboration

Local data collection (Islami Bank Hospital Mirpur as pilot, Continental as
scale-up) requires BMRC/NREC ethical clearance and a physician Principal
Investigator. See `docs/` for the pitch and protocol outline. All data must be
de-identified at source; identifiable data never leaves the hospital.
