# Translation quality evaluation

## Round 1: NLLB-200-distilled-600M, rows 300–399

File: `eval_rows300-399_nllb600m_labelled.csv`

All 293 unique model-translated sentences from rows 300–399 (sentences taken
from the translation memory are excluded) were judged one by one.

**Who judged:** an AI assistant (Claude), reading English and Bengali side by
side. These labels are **not clinician-verified** and should be treated as a
first-pass estimate until a clinician reviews them.

**Labels**
- `error`: the Bengali changes the clinical meaning: wrong word sense
  (vascularity → "addiction"), inverted meaning ("clear without infiltrate" →
  "infiltrate clear without lungs"), a dropped finding, or garbled beyond use.
- `ok`: meaning preserved (awkward grammar alone is not an error).
- `src_damaged`: the English source was already broken by IU X-ray
  de-identification ("The are intact."). Excluded from scoring.

**Results** (260 sentences with intact English source)
- Meaning errors: **40 / 260 = 15.4%** of model-translated sentences.
- Round-trip chrF does not separate errors from good translations:

| chrF bucket | n | errors | error rate |
|---|---|---|---|
| < 0.3 | 12 | 6 | 50.0% |
| 0.3–0.4 | 19 | 2 | 10.5% |
| 0.4–0.5 | 30 | 7 | 23.3% |
| 0.5–0.6 | 42 | 11 | 26.2% |
| 0.6–0.7 | 45 | 5 | 11.1% |
| 0.7–0.8 | 39 | 5 | 12.8% |
| ≥ 0.8 | 73 | 4 | 5.5% |

  Best gate (reject chrF < 0.3): precision 0.50, recall 0.15. 25 of 40 errors
  score ≥ 0.5. Two failure modes: correct transliterated terms back-translate
  badly (false alarms), and fluent inversions back-translate fluently (misses).
  Round-trip is kept as a review aid (`back` column), not as a gate.

## Next
Re-run rows 300–399 with the larger NLLB models and judge the same sentences
with the same criteria, to measure whether model size reduces the error rate.

## Round 2: NLLB 600M vs 1.3B, rows 300–399 (after round-1 fixes)

Files: `eval_round2_rows300-399_600m_labelled.csv`, `eval_round2_rows300-399_1b_labelled.csv`

Same 309 unique sentences translated by both models with the same pipeline
(lexicon, checks, retries). Judged with the same criteria and by the same AI
assistant (Claude); **not clinician-verified**.

| Intact-source sentences (n = 271) | 600M | 1.3B |
|---|---|---|
| Accepted by the pipeline | 256 | 252 |
| Meaning errors among accepted | **8 (3.1%)** | 17 (6.7%) |
| Meaning errors, all | 16 | 26 |
| Good translations rejected | 7 | 10 |
| Median round-trip chrF (accepted) | 0.681 | 0.698 |

Errors shared by both: 12. Only 600M: 4. Only 1.3B: 14 (e.g. apical →
"coastal", air space → "atmosphere", grossly → "seriously", ascending →
"upgrading").

**Decision:** keep NLLB-200-distilled-600M. The 1.3B writes more fluent
Bengali (higher chrF) but makes more meaning errors, and is slower.

**Caveats (important):**
- The round-1 lexicon fixes were derived from the 600M's errors on these same
  rows, so 3.1% is optimistic for the 600M, and the comparison may favour it.
  The 15.4% → 3.1% drop shows the fixes work on the errors they target, not
  the corpus-wide error rate.
- An unbiased error rate needs sentences neither model was tuned on: after the
  full run, judge a random sample from rows never used during development.
- Higher chrF with more meaning errors is further evidence that round-trip
  scores track fluency, not clinical correctness.

## Round 3: held-out evaluation, rows 2500–2699 (NLLB 600M)

File: `eval_round3_heldout_rows2500-2699_sample200_labelled.csv`

These rows were never used during development or tuning. From the 535
accepted unique model-translated sentences, 200 were drawn at random
(`pandas.sample(n=200, random_state=7)`) and judged with the same criteria
by the same AI assistant (Claude); **not clinician-verified**.

| | count | rate (95% Wilson CI) |
|---|---|---|
| Judged | 200 | |
| English source damaged by de-identification | 22 | excluded |
| Intact source | 178 | |
| **Meaning errors** | **20** | **11.2% (7.4–16.7%)** |
| – serious (a clinical finding changed) | 14 | 7.9% (4.7–12.8%) |
| – minor (attribute or non-finding sentence) | 6 | |

**This is the reportable estimate** for model-translated sentences that pass
the pipeline's checks. It is much higher than the 3.1% measured on the rows
used for tuning (round 2), which confirms that figure was optimistic.

Context: in this run 40% of sentences came from the translation memory and
5% from list-number rules (not model-translated; their correctness depends
on clinician verification of the memory), so the share of *all* corpus
sentences with an error is lower than 11%, roughly 6%, and the chance that a
*report* contains at least one error is substantially higher than 11%.

Error patterns: recurring word senses (vascular → "nervous/neurological" ×2,
tortuous → "constriction", lucency → "brightness", senescent → "harmful",
confluent → "parallel") and one laterality loss ("right mid lung nodule" →
"exactly in the middle"). Fixes after this round: a laterality check
(English right/left must appear as ডান/বাম) and 14 lexicon entries. These
fixes were derived from this sample, so a new held-out sample is needed to
measure their effect.

**Recommendation:** treat the machine-translated corpus as *silver* training
data. Build a small *gold* test set by having a clinician post-edit a
stratified sample of test-split reports, and report all clinical-efficacy
results on the gold set.

---

## Full corpus: runs 1–4 (7 Dec 2026)

All 3,199 studies, NLLB-200-distilled-600M. Runs 2–4 used `--reuse`: sentences
accepted in the previous run with no English left (and, from run 4, containing
the Bengali of every lexicon term in their English) were kept; only the rest
went back to the model.

| | Run 1 | Run 2 | Run 3 | Run 4 (final) |
|---|---|---|---|---|
| Change | — | +18 lexicon terms, drop de-id fragments | repetition check, +15 terms | lexicon-aware reuse, +7 terms |
| Sentences | 20,533 | 20,065 | 20,065 | 20,065 |
| Re-translated | 6,654 (all) | 462 | 358 | 707 |
| Accepted reports | 87.3% | 89.7% | 90.3% | 90.1% |
| Needs review | 406 | 331 | 309 | 316 |
| `english_leak` | 197 | 117 | 91 | 85 |

Run 4 accepts slightly fewer reports than run 3 because sentences that had
passed with a wrong term (e.g. ankle → আঙুল "finger", displaced → স্থানান্তরিত
"moved") were re-translated and some of them now fail a check: flagged rather
than silently accepted.

The remaining English is mostly whole untranslated clauses ("of the", "with"),
which more lexicon entries won't fix. **Run 4 is the silver training corpus.**
Needs-review reports (9.9%) are excluded from training.

The clinician gold sheet (`gold_set.py make`, 100 test reports) was built from
**run 1**, so the clinician-measured error rate describes run-1 translations;
runs 2–4 changed only a small share of sentences.

Known residual errors seen in run 4 output (accepted, not caught by checks):
"Follow up to resolution recommended" → imperative with "resolution" in the
screen-resolution sense; "midline sternotomy" → মাঝারি লাইন ("medium line").

---

## Clinician review, round 1 (10 Dec 2026)

100 test-split reports (50 normal / 50 abnormal, seed 42), run-1 translations,
reviewed by a physician. Unique sentences, excluding 15 "can't judge" (English
damaged by de-identification) and 1 not yet reviewed:

| Verdict | Count | % | 95% CI |
|---|---|---|---|
| Correct | 287/359 | 79.9% | 75.5–83.8 |
| Minor fix | 57/359 | 15.9% | 12.5–20.0 |
| Serious error | 15/359 | 4.2% | 2.5–6.8 |

- Translation-memory sentences: 0/97 serious. Model sentences: 15/262 = 5.7% (3.5–9.2).
- Reports with ≥1 serious error: 13/99 = 13.1% (7.8–21.2).
- The automatic checker flagged only 3 of the 15 serious errors (~20% recall):
  27% of its needs-review sentences were serious vs 4.8% of its accepted ones,
  so the flags are informative, but most serious errors pass the checks. This
  supports a clinician-verified gold test set.
- Clinician-measured serious rate (4.2% overall, 5.7% model) is lower than the
  AI-judged held-out estimate (7.9%); different samples and judges.

Preliminary: 8 sentences sent back for a second look (2 "serious" verdicts with
no corrected sentence, 3 corrections marked unsure, 1 dropped "right", 1 typed
"৪ mm" for 8 mm, 1 unreviewed). `results/gold_round1/gold_followup.csv`.


### Round 1 follow-up: final gold set (10 Dec 2026)

The clinician fixed 6 of the 8 sent-back sentences (unsure marks resolved,
ডান restored, ৮ mm). For 2 sentences she could not give a reliable Bengali
version (uid 2935 "left bronchovascular crowding without typical findings of
pulmonary edema"; uid 1134 "left chest XXXX with tip in the mid SVC"). Both
keep their "serious error" verdict (the machine version is wrong); their
reports are marked `gold_usable=0`.

**Final:** 375/375 unique sentences reviewed; 360 judged:
80.0% correct, 15.8% minor fix, **4.2% serious (95% CI 2.5–6.8)**; model
sentences 5.7% serious, translation-memory sentences 0/97. 13/100 reports had
≥1 serious error in the machine version. **98 of 100 reports are usable gold
references** (`results/gold_final/gold_test.csv`, `gold_usable == 1`).

96 of 138 translation-memory entries are now marked `verified_by_clinician=1`
(every TM sentence she saw was judged correct).

---

## Stage A: English image → report baseline (10 Dec 2026)

Two-view DenseNet-121 (ImageNet) + 3-layer Transformer decoder, IU X-ray
findings, patient-level split 2,239 / 320 / 640, beam 3, trigram blocking.

| Run | Best epoch chosen by | Test BLEU-1 | BLEU-4 | METEOR | ROUGE-L | Different reports (of 640) |
|---|---|---|---|---|---|---|
| 1 | val BLEU-4 (epoch 1) | 0.249 | 0.091 | 0.142 | 0.342 | 10 (60% one report) |
| **2** | **val CIDEr (epoch 11)** | **0.428** | **0.150** | **0.176** | **0.366** | **117 (29% one report)** |

Run 1 collapsed to the all-normal template: BLEU-4 rewards it on IU X-ray, so
selecting on BLEU-4 kept the epoch-1 model, and no positive finding was ever
generated. Selecting on CIDEr (which down-weights text common to every report)
fixed this.

For orientation only (different split and preprocessing): R2Gen (Chen et al.,
2020) reports BLEU-1 0.470, BLEU-4 0.165, METEOR 0.187, ROUGE-L 0.371 on IU X-ray.

Word overlap does not show whether findings are *right*: the test summary
counts mentions (e.g. nodule 38 generated vs 40 in references) but some of
those are negated ("no ... nodules or masses") and none are checked against
the specific study. Clinical efficacy (per-finding precision/recall with
negation) is the next measurement.


## Stage B: Bengali model, first run (10 Dec 2026)

Same architecture, trained on the 2,029 accepted run-4 Bengali reports, test
on the 98 clinician-verified gold references: BLEU-1 0.383, BLEU-4 0.152,
ROUGE-L 0.371; 21 different reports for 98 studies. The checkpoint was epoch 6,
chosen on a noisy validation CIDEr spike (0.535) although epochs 13–15 had
similar CIDEr (~0.51) with 3× more varied reports. Fix: an epoch is now judged
on the mean of its validation score and the two before it (`--smooth 3`).

## Finding labeler (10 Dec 2026)

`model/labeler.py`: 14 findings, English and Bengali patterns, negation
(English cue before the finding; Bengali negation after it, back to the clause
start or to "কোন" when a statement ends before it; "ছাড়া" = without).
Development check on the 362 unique gold sentence pairs: English labels on the
English sentence = Bengali labels on the clinician's Bengali in 362/362 after
fixes (94.5% before). These pairs were used for development, so the held-out
checks are `--check-parallel` (full corpus) and `--check-mesh` (English
labeler vs MeSH indexing).

### Labeler check vs MeSH, and first clinical scores (10 Dec 2026)

English labeler vs IU X-ray MeSH tags (3,199 reports, findings + impression;
not used for development): micro P/R/F1 0.847 / 0.961 / 0.900, macro F1 0.837,
normal-vs-abnormal F1 0.957. Lowest precision: pneumothorax 0.29 (49 predicted
vs 16 tagged), edema 0.59, effusion 0.63, nodule 0.63. Likely cause: negation
placed after the finding ("pneumothorax is not seen", "has resolved"), now
handled; to be re-checked.

Clinical efficacy on the same 98 gold studies:

| Model | micro P | micro R | micro F1 | macro F1 | abnormal-vs-normal F1 |
|---|---|---|---|---|---|
| English (Stage A run 2, epoch 11) | 0.261 | 0.094 | 0.138 | 0.084 | 0.509 |
| Bengali (Stage B run 1, epoch 6) | 0.091 | 0.015 | 0.026 | 0.010 | 0.038 |

Both models mostly write normal reports and rarely state findings (recall
0.09 / 0.02). With 98 studies the per-finding support is 1–14, so these are
rough. The Bengali checkpoint is the noisy-selection one; retrain with
`--smooth 3` before comparing.

Disagreement review (`--show`, 10 Dec): most pneumothorax/effusion/airspace
disagreements were labeler bugs, not translation errors: (1) an English rule
breaking clauses at ", large/small ..." split negated lists ("No consolidation,
large pleural effusion, or pneumothorax is identified" → present); (2) Bengali
বড় ("large") treated as a verb, ending negation scope; (3) Bengali "X এর কোনো
প্রমাণ ছাড়াই" not negating X; (4) Bengali comma splitting inside
স্বাভাবিকভাবে; plus pericardial effusion counted as pleural, Bengali
রেজোলিউশন not read as resolved. All fixed with regression tests; the scores
above (MeSH, parallel, model clinical scores) must be re-run. Some remaining
disagreements are true translation errors (e.g. "ক্রাউডিং ছাড়া কনসোলিডেশন,
প্লুরাল ইফিউশন বা নিউমোথোরাক্স": no verb, reads as present). By design,
uncertain mentions ("may represent edema", "cannot exclude") count as present,
which MeSH indexing does not tag.

**After the fixes (re-run 10 Dec):**

| Labeler check | micro P | micro R | micro F1 | macro F1 | abnormal F1 |
|---|---|---|---|---|---|
| English vs MeSH (3,199) | 0.867 | 0.960 | 0.911 | 0.877 | 0.960 |
| Bengali vs English, all (3,199) | 0.941 | 0.950 | 0.945 | 0.898 | 0.970 |
| Bengali vs English, accepted (2,883) | 0.963 | 0.955 | 0.959 | 0.929 | 0.977 |

MeSH precision rose for pneumothorax 0.30 → 0.82 and effusion 0.64 → 0.83.
Weakest remaining: Bengali pneumothorax (F1 0.58 all / 0.71 accepted, Bengali
over-calls) and nodule/mass recall 0.74. The labeler also gives the same labels
on comma-free cleaned text (model output format): 362/362 gold pairs.

Model clinical scores on the 98 gold studies (re-run, little change):
English micro F1 0.138, abnormal F1 0.509; Bengali (epoch-6 checkpoint) micro
F1 0.030, abnormal F1 0.047.


## Stage A/B experiment, run 1: baseline vs finding head (11 Dec 2026)

One seed (42), all four settings; logs in `results/stage_ab_run1/`. Clinical
scores on the 98 gold studies.

| Run | Best epoch | BLEU-4 | CIDEr | Clinical P / R / F1 | Abnormal F1 | Different reports |
|---|---|---|---|---|---|---|
| en_base | 14 | 0.120 (640) | 0.408 | 0.294 / 0.078 / 0.123 | 0.415 | 152 / 640 |
| en_head | 5 | 0.150 (640) | 0.427 | 0.500 / 0.062 / 0.111 | 0.333 | 8 / 640 |
| bn_base | 19 | 0.180 (98) | 0.853 | 0.000 / 0.000 / 0.000 | 0.407 | 55 / 98 |
| **bn_head** | 18 | 0.140 (98) | 0.619 | **0.550 / 0.175 / 0.265** | **0.517** | 27 / 98 |

- Bengali: the finding head took clinical F1 from 0 to 0.265; the model now
  states findings (cardiomegaly P 1.00 R 0.27; degenerative spine P 0.67 R 0.31)
  at some cost in BLEU-4. One seed, 98 studies: needs seeds and intervals.
- English + head failed through selection, not training: CIDEr-based selection
  kept epoch 5 (8 different reports); its validation clinical F1 later reached
  0.226 (epoch 13), above the baseline's best (0.211), but patience stopped the
  run at epoch 15. The finding loss slows early training and CIDEr does not
  reward correct findings.
- Fixes for run 2: select on CIDEr + clinical F1 (`--select combined`), no
  epoch before 10 (`--min-epochs 10`); 3 seeds; bootstrap 95% intervals and a
  paired head-vs-baseline bootstrap on the same studies.
- en_base BLEU-4 (0.120) is below the earlier single run (0.150): run-to-run and
  selection variance, another reason for several seeds.


## Stage A/B experiment, run 2: 3 seeds (11 Dec 2026)

Seeds 42, 43, 44; selection on CIDEr + clinical F1 (3-epoch mean, epoch >= 10).
Kaggle: https://www.kaggle.com/code/tamimhaque1921549042/banglarad ; summary in
`results/stage_ab_run2/summary.txt`. Clinical scores on the 98 gold studies;
BLEU/CIDEr on 640 test studies (English) and the 98 gold studies (Bengali).

| Setting | BLEU-4 | CIDEr | Clinical P | Clinical R | Clinical F1 | Abnormal F1 | Different reports |
|---|---|---|---|---|---|---|---|
| English baseline | 0.124 ± 0.009 | 0.440 ± 0.021 | 0.308 ± 0.075 | 0.089 ± 0.048 | 0.132 ± 0.058 | 0.366 ± 0.133 | 158 ± 29 / 640 |
| English + head | 0.135 ± 0.007 | 0.464 ± 0.023 | 0.375 ± 0.064 | 0.188 ± 0.016 | 0.250 ± 0.027 | 0.541 ± 0.066 | 193 ± 25 / 640 |
| Bengali baseline | 0.150 ± 0.007 | 0.685 ± 0.070 | 0.200 ± 0.100 | 0.069 ± 0.066 | 0.099 ± 0.085 | 0.364 ± 0.158 | 54 ± 8 / 98 |
| Bengali + head | 0.168 ± 0.012 | 0.714 ± 0.130 | 0.272 ± 0.126 | 0.074 ± 0.009 | 0.115 ± 0.019 | 0.434 ± 0.111 | 42 ± 15 / 98 |

Paired bootstrap, head minus baseline (clinical micro F1), per seed:
English +0.084 / +0.113 / +0.157 (P(not better) 0.103 / 0.036 / 0.016);
Bengali +0.068 / -0.060 / +0.038 (0.047 / 0.844 / 0.210).

- English: the head improved clinical F1 in all 3 seeds and doubled recall,
  with slightly higher BLEU-4/METEOR and more varied reports.
- Bengali: no consistent clinical-F1 gain; the head reduced seed variance
  (SD 0.085 -> 0.019) and raised abnormal F1 and BLEU-4. Run 1's 0.000 -> 0.265
  (one seed, CIDEr selection) did not replicate.
- 4 of 12 runs chose epochs 35-37 of 40: longer training may help.
- The three seeds share the same 98 test studies, so per-seed p-values are not
  independent; a pooled bootstrap over seeds is the right combined test.

**Pooled paired bootstrap over the three seeds** (`model/pooled_eval.py`,
5,000 resamples of the 98 gold studies, the same studies for every seed;
statistic = head minus baseline averaged over seeds; `results/stage_ab_run2/pooled.json`):

| Language | Metric | Baseline | Head | Difference (95% CI) | P(head not better) |
|---|---|---|---|---|---|
| English | clinical micro F1 | 0.132 | 0.250 | +0.118 (+0.038 to +0.195) | 0.002 |
| English | clinical recall | 0.089 | 0.188 | +0.099 (+0.036 to +0.160) | 0.002 |
| English | abnormal F1 | 0.366 | 0.541 | +0.175 (+0.038 to +0.309) | 0.007 |
| Bengali | clinical micro F1 | 0.099 | 0.115 | +0.015 (-0.033 to +0.062) | 0.281 |
| Bengali | clinical recall | 0.069 | 0.074 | +0.005 (-0.031 to +0.039) | 0.427 |
| Bengali | abnormal F1 | 0.364 | 0.434 | +0.070 (-0.057 to +0.196) | 0.135 |

English: significant on all three. Bengali: not significant. English recall
gains come mostly from degenerative spine (0.17 -> 0.43), cardiomegaly
(0.09 -> 0.18), effusion and granuloma; per-finding support is 1-14 studies.

## Stage C1: write in English, then translate (12 Dec 2026)

**Question.** The finding head doubled English clinical F1 but barely helped
Bengali (C2, the model trained to write Bengali directly). Is the gap in
Bengali *generation*? C1 lets the English model write the report and the
corpus pipeline (`data/translate_reports.py`: NLLB-200 600M, lexicon masking,
translation memory, checks, retries) translate it. No training.

**Setup** (`model/c1.py`, `notebooks/banglarad_c1_kaggle.ipynb`, Kaggle GPU):
the saved English test predictions of all 6 runs (base/head x seeds 42-44) on
the 98 gold studies -> 588 reports, 169 distinct. Same references (the
physician-corrected gold), same cleaning and scorer as C2; C2 numbers
reproduce exactly. One change: the generated English has no commas (training
text was cleaned), so the translation memory's English keys were matched
without commas (`tm_c1.csv`): memory hits 61% -> 72%, translations unchanged.

**Translation run:** 2,265 sentences, 1,628 (71.9%) from the translation
memory, 287 unique sentences translated by NLLB; 583/588 reports (99.1%)
passed every check (head runs 96.9-99.0%, base 100%). 12 reports carried an
`<unk>` token from the English model.

**Results** (98 gold studies, mean ± SD over seeds; `results/c1/`):

| System | BLEU-4 | CIDEr | Clinical precision | Clinical recall | Clinical F1 | Abnormal F1 |
|---|---|---|---|---|---|---|
| C2 baseline (direct) | 0.150 ± 0.007 | 0.685 ± 0.070 | 0.200 ± 0.100 | 0.069 ± 0.066 | 0.099 ± 0.085 | 0.364 ± 0.159 |
| C2 + finding head | 0.168 ± 0.012 | 0.715 ± 0.130 | 0.272 ± 0.126 | 0.074 ± 0.009 | 0.115 ± 0.019 | 0.434 ± 0.111 |
| C1 baseline (translate) | 0.162 ± 0.012 | 0.777 ± 0.070 | 0.300 ± 0.097 | 0.085 ± 0.051 | 0.127 ± 0.064 | 0.366 ± 0.133 |
| **C1 + finding head** | 0.146 ± 0.018 | 0.621 ± 0.110 | 0.332 ± 0.068 | **0.169 ± 0.018** | **0.224 ± 0.031** | **0.537 ± 0.067** |

**Pooled paired bootstrap** (5,000 resamples of the 98 studies, shared by the
3 seeds; B minus A averaged over seeds; P = P(B not better)):

| Comparison (B vs A) | Metric | A | B | Difference (95% CI) | P |
|---|---|---|---|---|---|
| C1 head vs C2 head | clinical F1 | 0.115 | 0.224 | +0.109 (+0.048 to +0.171) | < 0.0002 |
| | clinical recall | 0.074 | 0.169 | +0.095 (+0.049 to +0.142) | < 0.0002 |
| | abnormal F1 | 0.434 | 0.537 | +0.103 (-0.021 to +0.220) | 0.052 |
| C1 base vs C2 base | clinical F1 | 0.099 | 0.127 | +0.027 (-0.044 to +0.097) | 0.230 |
| C1 head vs C1 base | clinical F1 | 0.127 | 0.224 | +0.097 (+0.028 to +0.163) | 0.004 |
| | clinical recall | 0.085 | 0.169 | +0.085 (+0.029 to +0.137) | 0.002 |
| | abnormal F1 | 0.366 | 0.537 | +0.171 (+0.037 to +0.301) | 0.007 |

**Reading.**
- Translating the English model's report nearly **doubles Bengali clinical F1**
  over writing Bengali directly (0.115 -> 0.224) and more than doubles recall.
  C1 keeps most of the English model's clinical F1 (0.250 on the English
  references; the two reference sets differ, so this is approximate).
- Through the translation, the **finding head's English gain survives**
  (C1 head vs C1 base: +0.097, P = 0.004). So the head works; what failed in
  C2 is learning to write Bengali findings from about 2,000 translated reports.
- Without the finding head, C1 and C2 are close (P = 0.23): translation helps
  because the English model states findings, not because translated text is
  easier to score. C1 head states at least one finding in 24% of reports
  (C2 head 16%; gold references 41%).
- **Word overlap disagrees again:** C1 head has the lowest BLEU-4 and CIDEr of
  the four while being clinically best.

**Caveats.** The gold references were made by correcting the same pipeline's
translations of the original reports, so pipeline text may share wording with
them; C2 also learned from that pipeline's text, and C1 head's lower BLEU
argues against a style advantage, but it cannot be ruled out. C1 needs the
600M-parameter translator at inference (the in-browser demo still uses C2).
One reviewer, 98 studies: per-finding numbers stay rough.

## C1 in the browser: sentence table (12 Dec 2026)

The demo cannot run the 600M-parameter translator, so `model/sentence_table.py`
(`notebooks/banglarad_sentence_table_kaggle.ipynb`) translates offline every
sentence the published English model (`en_head_s42`) writes on all 3,199
studies, and the page swaps each English sentence for its translation.

- 3,199 reports, 863 distinct; 1,579 distinct sentences translated by the
  corpus pipeline; **1,542 accepted** (97.7%) go in the table (297 kB,
  `web/sentences_bn.json`). The 37 that failed a check stay in English.
- **Coverage on unseen studies** (table built from train + validation only,
  applied to the 640 test studies): **96.5% of sentences, 88.8% of reports
  fully in Bengali.**
- The batched predictions match the saved test predictions on all 98 gold
  studies (98/98).
- **Clinical F1 on the 98 gold studies** with the train + validation table
  (untranslated sentences left in English, which the labeler reads with its
  English rules): **0.265** (95% CI 0.149-0.371), abnormal F1 0.508. Same
  seed through the full pipeline (C1 head, seed 42): 0.258; the direct
  Bengali model the demo used before (C2 head, seed 42): 0.095.

The demo's default Bengali mode now uses this table; the direct Bengali model
stays available as "বাংলা (direct)". Results: `results/sentence_table/`.
