---
license: other
license_name: research-only-iu-xray-derived
language:
- bn
- en
tags:
- radiology
- chest-x-ray
- report-generation
- bengali
- medical-imaging
pipeline_tag: image-to-text
---

# BanglaRAD: chest X-ray report generation in Bengali and English

Two models that read a chest X-ray study (a frontal and a lateral view) and
write the Findings section of a radiology report: one in **Bengali**
(`bn_head_s42/`) and one in **English** (`en_head_s42/`).

Code, data pipeline, full evaluation and the technical report:
**https://github.com/TamimHq/BanglaRAD**. Live demo: the BanglaRAD Space.

> **Research prototype, not a medical device.** The reports can be fluent and
> clinically wrong. Do not use them for diagnosis or patient care.

## Model

| | |
|---|---|
| Encoder | DenseNet-121 (ImageNet start), two views, 7×7 grid per view = 98 region features |
| Finding head | 14 findings predicted from the image; their probabilities become 14 extra tokens the decoder attends to |
| Decoder | 3-layer Transformer, d = 512, tied embeddings, word-level vocabulary |
| Decoding | beam 3, trigram blocking |
| Size | 20.5 M parameters |
| Selection | epoch chosen on validation by CIDEr + clinical F1 (3-epoch smoothing) |

Seed 42 was chosen before training as the seed to publish. It was not picked by
test score.

## Training data

- **Images and English reports:** IU X-ray (Indiana University / Open-i), 3,199
  studies, split by patient 2,239 / 320 / 640. 2,943 studies (92%) have a
  lateral image; for the other 256 the frontal is used as both views.
- **Bengali reports:** machine-translated (NLLB-200 600M) sentence by sentence,
  with a 255-term radiology lexicon, a 138-entry translation memory (96 entries
  checked by a physician) and automatic quality checks; 90.1% of reports passed
  the checks and were used for training.
- **Bengali test set:** 100 test reports corrected by Dr. Tamanna Haque, MBBS (98 usable).
  Of 360 judged machine-translated sentences, 4.2% had a serious error.

## Results (test set, this seed)

| Model | BLEU-4 | CIDEr | Clinical precision | Clinical recall | Clinical F1 |
|---|---|---|---|---|---|
| `en_head_s42` | 0.129 | 0.463 | 0.448 | 0.203 | 0.280 |
| `bn_head_s42` | 0.154 | 0.577 | 0.190 | 0.063 | 0.095 |

Clinical scores compare 14 findings stated in the generated and the reference
report (bilingual rule labeler), on the 98 physician-checked studies.

Over 3 seeds, the finding head improved English clinical F1 from 0.132 to 0.250
(+0.118, 95% CI +0.038 to +0.195, P = 0.002). For Bengali, the gain (+0.015) was
not significant (P = 0.28). See the GitHub repository for every seed.

**Best Bengali reports come from the English model plus translation.** Translating the
reports of the English finding-head models with the project's self-checking NLLB pipeline gives Bengali
clinical F1 0.224 (3 seeds) against 0.115 for the direct Bengali model (P < 0.001).
The in-browser demo gets the same effect without the 600M-parameter translator: every
sentence `en_head_s42` writes on the dataset was translated offline and checked, and the
page looks each sentence up (1,542 sentences; 96.5% of sentences on unseen studies covered;
clinical F1 0.265 against 0.095 for `bn_head_s42`).

## Limitations

- Small dataset (about 2,200 training studies) from one US hospital network.
  Behaviour on Bangladeshi hospital images is unknown.
- Low clinical recall: the models miss most abnormal findings and lean towards
  "normal" reports. The Bengali model is weaker than the English one.
- The Bengali training text is machine-translated, so errors in it can be learned.
- The models write a report for any image, including images that are not chest X-rays.

## Usage

```bash
git clone https://github.com/TamimHq/BanglaRAD && cd BanglaRAD
pip install torch torchvision pandas pillow huggingface_hub
huggingface-cli download TamimHq/banglarad --local-dir weights
python model/predict.py --model weights/bn_head_s42 --frontal frontal.png --lateral lateral.png
```

```python
import sys; sys.path.insert(0, "model")
import predict
bundle = predict.load("weights/bn_head_s42")
print(predict.predict(bundle, "frontal.png", "lateral.png")["report"])
```

### In the browser

`onnx/bn_head_s42/` and `onnx/en_head_s42/` hold ONNX versions (weights stored as fp16,
computed in fp32; about 43 MB per language) used by the in-browser demo. They write the
same reports as the PyTorch checkpoints (checked by `model/export_onnx.py`).

## License

The code is MIT-licensed. These weights were trained on IU X-ray and are shared
for research and education only, under the terms of that dataset.

## Author

Md Tamim Haque. Bengali gold-set review and translation-memory checks: Dr. Tamanna Haque, MBBS.
