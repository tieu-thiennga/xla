#!/bin/bash
# End-to-end pipeline for HVI-MAR on an M1 Pro (16 GB).
# Usage: bash src/pipeline/run_all.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
PY=".venv/bin/python"
CKPT="output/checkpoints/refinement_head.pth"
OUT="output/images"

echo "==> [0/4] validate metrics"
$PY src/pipeline/00_validate_metrics.py

echo "==> [1/4] cache HVI base images (skips if already present)"
$PY src/pipeline/01_cache_base.py --split Test

echo "==> [2/4] infer test set with the final refinement head + quality guard"
$PY src/pipeline/03_infer_test.py --checkpoint "$CKPT" --out "$OUT"

echo "==> [3/4] evaluate metrics / z-score"
$PY src/pipeline/05_evaluate.py --out output/reports/eval_submission.json

echo "==> [4/4] quality report (clip, near, noise, halo, color)"
$PY src/pipeline/07_quality_report.py --folder "$OUT" --out output/reports/quality_submission.json

echo "Done. Submission images: $OUT/"
