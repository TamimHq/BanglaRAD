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
