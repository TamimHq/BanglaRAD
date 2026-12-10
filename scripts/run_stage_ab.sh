#!/usr/bin/env bash
# Stage A/B experiments on Kaggle: English and Bengali, baseline vs + finding head,
# for several seeds, then a summary with paired comparisons on the 98 gold studies.
# Use in a notebook cell, then "Save Version -> Save & Run All" (runs in the background,
# keeps /kaggle/working):
#   !git clone https://github.com/TamimHq/BanglaRAD.git
#   !pip install -q pycocoevalcap
#   !SEEDS="42 43 44" bash BanglaRAD/scripts/run_stage_ab.sh
# Each training run takes ~15-25 min; 3 seeds x 4 runs is ~4-6 hours.
# Needs inputs: the IU X-ray Kaggle dataset and banglarad-corpus-v4 (manifest_bn.csv).
SEEDS=${SEEDS:-"42 43 44"}
REPO=$(cd "$(dirname "$0")/.." && pwd)
W=/kaggle/working
PREP=$W/iu_xray_processed
GOLD=$REPO/results/gold_final/gold_test.csv
BN=$(find /kaggle/input -name manifest_bn.csv | head -1)
R=$W/runs
mkdir -p $R

echo "[run] seeds: $SEEDS | Bengali corpus: ${BN:-NOT FOUND}"
python $REPO/data/prepare_iu_xray.py --data-root /kaggle/input

for seed in $SEEDS; do
  for tag in base head; do
    head=""; [ "$tag" = head ] && head="--finding-head"
    n=en_${tag}_s$seed
    echo; echo "================ $n ================"
    python $REPO/model/train.py --lang en $head --seed $seed --out $R/$n 2>&1 | tee $R/$n.log
    python $REPO/model/clinical_eval.py --pred $R/$n/test_predictions.csv --lang en \
        --only-uids $GOLD --out $R/$n/clinical_gold98.json
    if [ -n "$BN" ]; then
      n=bn_${tag}_s$seed
      echo; echo "================ $n ================"
      python $REPO/model/train.py --lang bn --manifest "$BN" --gold $GOLD --seed $seed \
          --image-cache $PREP/images_256.npz $head --out $R/$n 2>&1 | tee $R/$n.log
      python $REPO/model/clinical_eval.py --pred $R/$n/test_predictions.csv --lang bn \
          --out $R/$n/clinical_gold98.json
    fi
  done
  # paired: finding head (B) vs baseline (A), same seed, same 98 gold studies
  python $REPO/model/clinical_eval.py --pred $R/en_base_s$seed/test_predictions.csv \
      --pred-b $R/en_head_s$seed/test_predictions.csv --lang en --only-uids $GOLD \
      --out $R/paired_en_s$seed.json
  [ -n "$BN" ] && python $REPO/model/clinical_eval.py --pred $R/bn_base_s$seed/test_predictions.csv \
      --pred-b $R/bn_head_s$seed/test_predictions.csv --lang bn --out $R/paired_bn_s$seed.json
  python $REPO/model/summarize_runs.py $R | tee $R/summary.txt   # updated after every seed
done
