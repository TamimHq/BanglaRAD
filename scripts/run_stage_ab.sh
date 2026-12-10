#!/usr/bin/env bash
# Stage A/B experiments on Kaggle: English and Bengali, baseline and + finding head.
# Use in a notebook cell, then "Save Version -> Save & Run All" so it runs in the
# background and /kaggle/working is kept:
#   !git clone https://github.com/TamimHq/BanglaRAD.git
#   !pip install -q pycocoevalcap
#   !bash BanglaRAD/scripts/run_stage_ab.sh
# Needs inputs: the IU X-ray Kaggle dataset and banglarad-corpus-v4 (manifest_bn.csv).
REPO=$(cd "$(dirname "$0")/.." && pwd)
W=/kaggle/working
PREP=$W/iu_xray_processed
GOLD=$REPO/results/gold_final/gold_test.csv
BN=$(find /kaggle/input -name manifest_bn.csv | head -1)
mkdir -p $W/runs

echo "[run] Bengali corpus: ${BN:-NOT FOUND}"
python $REPO/data/prepare_iu_xray.py --data-root /kaggle/input

for tag in base head; do
  head=""; [ "$tag" = head ] && head="--finding-head"
  echo; echo "================ English $tag ================"
  python $REPO/model/train.py --lang en $head --out $W/runs/en_$tag 2>&1 | tee $W/runs/en_$tag.log
  python $REPO/model/clinical_eval.py --pred $W/runs/en_$tag/test_predictions.csv --lang en \
      --only-uids $GOLD --out $W/runs/en_$tag/clinical_gold98.json
  if [ -n "$BN" ]; then
    echo; echo "================ Bengali $tag ================"
    python $REPO/model/train.py --lang bn --manifest "$BN" --gold $GOLD \
        --image-cache $PREP/images_256.npz $head --out $W/runs/bn_$tag 2>&1 | tee $W/runs/bn_$tag.log
    python $REPO/model/clinical_eval.py --pred $W/runs/bn_$tag/test_predictions.csv --lang bn \
        --out $W/runs/bn_$tag/clinical_gold98.json
  fi
done

python $REPO/model/summarize_runs.py $W/runs | tee $W/runs/summary.txt
