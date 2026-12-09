#!/bin/bash
# From-scratch branch: U-Net backbone (no pretrained weights) -> head -> guard.
# Prerequisite: output/checkpoints/scratch_base.pth from src/pipeline/10_train_scratch.py.
# The final operating point (detail 12 / gain 1.85 / transfer 4.2) was chosen on
# the held-out validation split only; it is the 3/4 configuration reported in
# README (AG is the only column still below the AWF target).
# Usage: bash src/pipeline/run_scratch.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
PY=".venv/bin/python"
BASE_W="output/checkpoints/scratch_base.pth"
HEAD_W="output/checkpoints/refinement_head_scratch.pth"
OUT="output/ablation/from_scratch"

if [ ! -f "$BASE_W" ]; then
  echo "missing $BASE_W — run: $PY src/pipeline/10_train_scratch.py" >&2
  exit 1
fi

echo "==> [1/4] cache from-scratch backbone outputs"
$PY src/pipeline/01_cache_base.py --kind scratch --weights "$BASE_W"

echo "==> [2/4] train refinement head on scratch base"
$PY src/pipeline/02_train_head.py --cache output/cache/scratch_train --out "$HEAD_W" \
    --epochs 24 --stage1 8 --ramp 4 --workers 0 --batch 8 --crop 256 \
    --lr 1e-4 --metric-weight 0.10 --val-every 2

echo "==> [3/4] infer test + quality guard"
$PY src/pipeline/03_infer_test.py --base output/cache/scratch_test --checkpoint "$HEAD_W" --out "$OUT" \
    --detail-max 12 --gain-max 1.85 --transfer-max 4.2

echo "==> [4/4] evaluate + quality"
$PY src/pipeline/05_evaluate.py --folder "$OUT" --out output/reports/eval_from_scratch.json
$PY src/pipeline/07_quality_report.py --folder "$OUT" --base output/cache/scratch_test \
    --out output/reports/quality_from_scratch.json

echo "Done. From-scratch images: $OUT/"
