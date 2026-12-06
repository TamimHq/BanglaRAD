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
| Bengali corpus | MT + clinical lexicon + human verification | 🔵 lexicon seeded, MT script ready |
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

1. Run `normalize_tags.py` and confirm pleural effusion + atelectasis become
   reliably evaluable.
2. Re-run `prepare_iu_xray.py` (adds `findings_marked` / `impression_marked`,
   which flag sentences damaged by de-identification, e.g. "The are intact.").
3. Run `mine_sentences.py` and add verified Bengali for the most frequent
   sentences to `lexicon/translation_memory.csv`.
4. Run `translate_reports.py`. Per sentence: memory → list-number rule →
   verb-less rewrite → check-and-retry loop (cached). If a masked term keeps
   being dropped, its Bengali form is written into the sentence and must
   appear in the output, or the sentence fails. Reports end `accepted` or
   `needs_review`; `bn_inline_terms`, `bn_redacted_sentences` and
   `bn_english_words` mark what to review first. `--leak-policy codemix`
   allows English medical terms in the Bengali. Checks also require every
   number to survive and reject Bengali command forms. `--roundtrip report`
   (default) back-translates each passing sentence and scores it with chrF;
   once a threshold is calibrated from `bn_roundtrip.csv`, `--roundtrip gate`
   rejects sentences below it.
5. Have a clinician verify the lexicon and translation memory, and review a
   stratified sample of translations, including some `accepted` ones.
6. Then: Bengali clinical-efficacy labeler and the Stage A English baseline.

Tests: `python tests/test_translate_pipeline.py` (no GPU needed).

## Clinical collaboration

Local data collection (Islami Bank Hospital Mirpur as pilot, Continental as
scale-up) requires BMRC/NREC ethical clearance and a physician Principal
Investigator. See `docs/` for the pitch and protocol outline. All data must be
de-identified at source; identifiable data never leaves the hospital.
