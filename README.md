# BanglaRAD — Bengali chest X-ray report generation

**Chest X-ray in, radiology report out, written directly in Bengali.** No public Bengali radiology reports exist, so BanglaRAD builds its own training data by self-checking machine translation, and evaluates on a test set corrected by a physician.

> Research prototype, not a medical device. See [DISCLAIMER.md](DISCLAIMER.md).

## Highlights

- **Bengali training corpus:** all 3,199 usable IU X-ray reports translated with a self-verifying pipeline (terminology masking, translation memory, meaning checks with retries); **90.1%** pass every check.
- **Physician-verified test set:** a physician (Dr. Tamanna Haque, MBBS) corrected the Bengali of 100 test reports (98 usable), which also measures the translation: **4.2%** of unique sentences had a serious meaning error.
- **Bilingual finding labeler:** 14 findings with English and Bengali negation rules; agrees with human MeSH indexing at **F1 0.911**, and English vs Bengali at **0.945**.
- **Finding head:** a classifier that tells the decoder which findings it sees **doubles English clinical F1** (0.132 → 0.250, pooled paired bootstrap **P = 0.002**, 3 seeds); trained directly on Bengali, the gain is small and not significant (P = 0.28).
- **Best Bengali: write in English, then translate.** Passing the English model's report through the same self-checking translation pipeline nearly **doubles Bengali clinical F1** over the direct Bengali model (0.115 → **0.224**, P < 0.001), with no extra training.

## Example

Test study 686 (seed 42). The reference is the physician-corrected Bengali; English glosses are ours.

| | Bengali report | English gloss |
| --- | --- | --- |
| **Reference** | কার্ডিওমেগালি সঙ্গে unfolded অ্যাওর্টা । কোন পালমোনারি ইডিমা নেই । কোনো ফোকাল কনসোলিডেশন নেই । কোন বড় প্লুরাল ইফিউশন নেই । নিউমোথোরাক্স এর কোন প্রমাণ নেই । | Cardiomegaly with unfolded aorta. No pulmonary edema. No focal consolidation. No large pleural effusion. No evidence of pneumothorax. |
| **Baseline** | হৃদপিণ্ডের আকার ও পালমোনারি ভাস্কুলারিটি স্বাভাবিক সীমার মধ্যে । ফুসফুসে কোনো ফোকাল এয়ারস্পেস ডিজিজ নেই । প্লুরাল ইফিউশন বা নিউমোথোরাক্স দেখা যায়নি । | Heart size and pulmonary vascularity within normal limits. No focal airspace disease. No pleural effusion or pneumothorax. *(misses the cardiomegaly)* |
| **+ finding head** | হৃদপিণ্ড আকার সামান্য প্রসারিত স্থিতিশীল মিডিয়াস্টিনাল এবং হাইলার কনট্যুর । কোনো ফোকাল অ্যালভিওলার কনসোলিডেশন বা নিশ্চিত প্লুরাল ইফিউশন দেখা যায়নি । পালমোনারি ইডিমার কোনো সাধারণ ফাইন্ডিং নেই । নিউমোথোরাক্স নেই । | Heart size mildly enlarged; stable mediastinal and hilar contours. No focal consolidation or definite effusion. No signs of pulmonary edema. No pneumothorax. |

A selected example: across the whole test set the Bengali model's gain is not significant (see Results).

## Try it

- **Online demo:** [huggingface.co/spaces/TamimHq/BanglaRAD](https://huggingface.co/spaces/TamimHq/BanglaRAD). Upload a chest X-ray, choose Bengali or English, get the report in a few seconds. The model runs in your browser (ONNX Runtime Web), so the image is never uploaded. Bengali uses the best system: the English model plus a table of 1,542 checked translations (96.5% of sentences on unseen studies; clinical F1 0.265 vs 0.095 for the direct Bengali model, same seed).
- **Python demo:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TamimHq/BanglaRAD/blob/main/notebooks/try_banglarad_colab.ipynb) the same models in PyTorch with a Gradio interface (Runtime → Run all).
- **Trained models:** [huggingface.co/TamimHq/banglarad](https://huggingface.co/TamimHq/banglarad) (seed 42, with the finding head). No training needed:

```bash
git clone https://github.com/TamimHq/BanglaRAD && cd BanglaRAD
pip install torch torchvision pandas pillow huggingface_hub
huggingface-cli download TamimHq/banglarad --local-dir weights
python model/predict.py --model weights/bn_head_s42 --frontal frontal.png --lateral lateral.png
```

Runs on a CPU in a few seconds per study. Research prototype, not a medical device.

## How it works

![Model architecture](docs/figures/architecture.svg)

1. **Data:** IU X-ray, 3,199 studies with a frontal image and a Findings section, split by patient 2,239 / 320 / 640. The model reads two views: 2,943 studies (92%) have a lateral image; for the other 256 the frontal is used twice.
2. **Silver corpus:** NLLB-200 (600M) translates sentence by sentence; lexicon terms are masked and restored, frequent sentences come from a translation memory, and each sentence is checked for lost terms, flipped negation, lost laterality, English left in, wrong numbers and repetition, with up to four retries. Only reports that pass train the Bengali model.
3. **Gold test set:** 100 test reports (50 normal, 50 abnormal) corrected sentence by sentence by Dr. Tamanna Haque, MBBS.
4. **Labeler:** reads English or Bengali and lists the findings stated as present, handling negation in both languages (Bengali negation comes after what it negates).
5. **Model:** a two-view DenseNet-121 encoder and a 3-layer Transformer decoder; the same model trains on English or Bengali. The finding head predicts 14 findings from the image and feeds them to the decoder as extra tokens.

## Results

Mean ± SD over seeds 42, 43, 44. Clinical scores on the 98 physician-verified studies; BLEU-4 on all 640 test studies (English) or the 98 gold studies (Bengali).

| Model | BLEU-4 | Clinical precision | Clinical recall | Clinical F1 | Normal vs abnormal F1 |
| --- | --- | --- | --- | --- | --- |
| English + finding head | 0.135 ± 0.007 | 0.375 ± 0.064 | 0.188 ± 0.016 | **0.250 ± 0.027** | **0.541 ± 0.066** |
| English baseline | 0.124 ± 0.009 | 0.308 ± 0.075 | 0.089 ± 0.048 | 0.132 ± 0.058 | 0.366 ± 0.133 |
| Bengali + finding head | 0.168 ± 0.012 | 0.272 ± 0.126 | 0.074 ± 0.009 | 0.115 ± 0.019 | 0.434 ± 0.111 |
| Bengali baseline | 0.150 ± 0.007 | 0.200 ± 0.100 | 0.069 ± 0.066 | 0.099 ± 0.085 | 0.364 ± 0.158 |
| **Bengali via translation** (English + head → pipeline) | 0.146 ± 0.018 | 0.332 ± 0.068 | 0.169 ± 0.018 | **0.224 ± 0.031** | **0.537 ± 0.067** |
| Bengali via translation (English baseline → pipeline) | 0.162 ± 0.012 | 0.300 ± 0.097 | 0.085 ± 0.051 | 0.127 ± 0.064 | 0.366 ± 0.133 |

![Finding head minus baseline, per seed and pooled](docs/figures/finding_head_effect.png)

What we learned along the way:

- **BLEU can hide a useless model.** Picking checkpoints by BLEU-4 kept a model that wrote the same "normal" report for 60% of studies and never stated a finding. Selection now uses CIDEr + clinical F1.
- **One run is not enough.** A single Bengali run showed clinical F1 rising from 0.000 to 0.265; three seeds and a pooled test showed no significant gain.
- **Why the Bengali model gains less:** the finding head works, but learning to *write* Bengali findings from about 2,000 translated reports is the bottleneck. Translating the English model's report keeps the head's gain (C1 head vs baseline +0.097, P = 0.004) and beats the direct Bengali model (+0.109, P < 0.001). It also has the lowest BLEU-4 of the Bengali systems: word overlap and clinical correctness disagree again.

Full numbers and analysis: [`results/EVAL_NOTES.md`](results/EVAL_NOTES.md).

## Reproduce

Training runs on a free Kaggle GPU.

- **Experiment notebook:** [`notebooks/banglarad_kaggle_train.ipynb`](notebooks/banglarad_kaggle_train.ipynb), pinned to the code version behind the results. It runs [`scripts/run_stage_ab.sh`](scripts/run_stage_ab.sh): 4 settings × 3 seeds, clinical scoring and paired tests (about 4–6 hours).
- **Runs on Kaggle:** [final 3-seed experiment](https://www.kaggle.com/code/tamimhaque1921549042/banglarad) · [development notebook](https://www.kaggle.com/code/tamimhaque1921549042/notebookc8ae294b61) (corpus building, first models). Executed copies with outputs are in [`notebooks/`](notebooks/).
- **Pooled test:** `python model/pooled_eval.py --dir results/stage_ab_run2/predictions --gold results/gold_final/gold_test.csv`
- **Offline tests** (no GPU): `python tests/test_translate_pipeline.py`, `tests/test_gold_set.py`, `tests/test_labeler.py`, `tests/test_stage_a.py`, `tests/test_predict.py`, `tests/test_web.py` (needs `cd web && npm install`)

```
data/        IU X-ray preparation, translation pipeline, gold-set tools, lexicon + translation memory
model/       dataset, model, training, inference (predict.py), ONNX export, labeler, evaluation
demo/        Gradio demo app (used by the Colab notebook)
web/         in-browser demo: ONNX Runtime Web, same reports as PyTorch
hf/          model card and Space README for Hugging Face
scripts/     the full experiment in one script
notebooks/   Kaggle notebooks (recipe + executed runs)
results/     evaluation notes, gold set, run summaries and predictions
docs/        figures, development log, publishing guide, hospital collaboration documents
tests/       offline tests
```

## Limitations

- Silver training data: about 6% of model-translated sentences carry a serious error.
- One physician reviewer and 98 test studies: per-finding scores are rough, and inter-rater agreement is not yet measured.
- Generated and reference reports are scored by the same rule-based labeler.
- IU X-ray is small, from one US health network, and damaged by de-identification in 42% of reports; Bangladeshi patients and equipment may differ.
- All models still miss most findings (mean clinical recall at most 0.19).

## Data and ethics

Only public, de-identified data were used (the Indiana University chest X-ray collection via its [Kaggle release](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university)); no Bangladeshi patient data. The physician corrected translations of these public reports. A planned extension with a Bangladeshi hospital requires ethics approval (BMRC/NREC) and on-site de-identification; see [`docs/project_pitch.md`](docs/project_pitch.md) and [`docs/study_protocol_outline.md`](docs/study_protocol_outline.md).

## License

Code: [MIT](LICENSE). The data files derived from IU X-ray (the Bengali corpus files, gold set and predictions under `results/`) remain subject to the terms of the original dataset; check them before reuse.

## Author

Md Tamim Haque · [GitHub](https://github.com/TamimHq) · [LinkedIn](https://linkedin.com/in/tamimhaque) · [tamimportfolio.com](https://tamimportfolio.com)

Thanks to Dr. Tamanna Haque, MBBS, who reviewed and corrected the Bengali test set and verified the translation memory. The project's working history is in [`docs/DEVELOPMENT_LOG.md`](docs/DEVELOPMENT_LOG.md).
