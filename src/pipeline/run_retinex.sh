#!/bin/bash
# Retinex + CNN ablation branch (no transformer).
#
#   Retinex prior U-Net backbone -> NLM-denoised base -> HVI refinement head
#   -> post-render (gamma / contrast / CLAHE) -> quality guard.
#
# Why the HVI head and not a retinex-trained head?  A head trained from
# scratch on this base, and a warm-start fine-tune of the HVI head, both scored
# *worse* than the HVI head itself (val z 0.39 and 0.98 vs 1.96 with
# post-render).  The retinex base already carries most of the signal; the HVI
# head is the best available conditioning on it.
#
# Quality note: the gamma-lifted base has ~4x the flat-region noise of the HVI
# base, and the contest metrics reward high-frequency energy well above GT.
# The operating point below keeps noise <= 0.030 and beats all four baseline
# metrics on the 87 validation images (z-bar +2.19).  On Test it reaches
# z-bar +2.14 but AG 0.0860 < 0.1052, i.e. it beats 3/4 metrics only.  The
# quality guard pulls 90/100 test images back towards the base to stop
# crushed blacks/halo, which is exactly the high-frequency energy AG rewards.
# Treat this branch as an ablation, not as a replacement for the HVI
# submission.  See README for the measured trade-off.
#
# Prerequisite: output/checkpoints/retinex_base.pth from `python train.py retinex`
# Usage: bash src/pipeline/run_retinex.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
PY=".venv/bin/python"
BASE_W="${RETINEX_BASE_WEIGHTS:-output/checkpoints/retinex_base.pth}"
HEAD_W="${HEAD_WEIGHTS:-output/checkpoints/refinement_head.pth}"
OUT="output/ablation/retinex"

if [ ! -f "$BASE_W" ]; then
  echo "missing $BASE_W — run: $PY train.py retinex (or set RETINEX_BASE_WEIGHTS)" >&2
  exit 1
fi

echo "==> [1/4] cache Retinex backbone outputs (Train + Test)"
$PY src/pipeline/01_cache_base.py --kind retinex --weights "$BASE_W" --split Train
$PY src/pipeline/01_cache_base.py --kind retinex --weights "$BASE_W" --split Test

echo "==> [2/4] tune the post-render operating point on 87 validation images"
$PY src/pipeline/12_tune_retinex.py \
    --cache output/cache/retinex_train \
    --checkpoint "$HEAD_W" \
    --details 2.5 --gains 1.30 --transfers 2.8 \
    --base-denoise 4 \
    --post-gammas 1.15 --post-contrasts 1.55 \
    --post-clahes 2.5 --post-clahe-tiles 8 --denoises 0 \
    --out output/reports/tune_retinex.json

echo "==> [3/4] infer test + base denoise + post-render + quality guard"
$PY src/pipeline/03_infer_test.py --base output/cache/retinex_test \
    --checkpoint "$HEAD_W" --out "$OUT" \
    --detail-max 2.5 --gain-max 1.30 --transfer-max 2.8 \
    --base-denoise 4 \
    --post-gamma 1.15 --post-contrast 1.55 \
    --post-clahe 2.5 --post-clahe-tile 8

echo "==> [4/4] evaluate + quality"
$PY src/pipeline/05_evaluate.py --folders \
    data/LOL-v2/Real_captured/Test/Low \
    data/LOL-v2/Real_captured/Test/Normal \
    output/cache/retinex_test \
    "$OUT" \
    --out output/reports/eval_retinex.json
$PY src/pipeline/07_quality_report.py --folder "$OUT" --base output/cache/retinex_test \
    --out output/reports/quality_retinex.json

echo "Done. Retinex images: $OUT/"
