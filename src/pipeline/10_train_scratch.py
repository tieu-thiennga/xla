#!/usr/bin/env python
"""CLI: train the from-scratch U-Net backbone (no external pretrained weights).

The implementation lives in :func:`src.training.train_scratch`; the notebook
calls the same function for the optional from-scratch branch.

Usage (M1 Pro, ~20-30 min):
    .venv/bin/python src/pipeline/10_train_scratch.py --epochs 60 --stage1 15
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.training import train_scratch  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "LOL-v2" / "Real_captured"))
    parser.add_argument("--out", default=str(ROOT / "output" / "checkpoints" / "scratch_base.pth"))
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--output-mode", default="gamma_res",
                        choices=["gamma_res", "gamma", "residual", "direct"])
    parser.add_argument("--local-scale", type=float, default=0.20)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--stage1", type=int, default=15, help="reconstruction-only epochs")
    parser.add_argument("--ramp", type=int, default=5)
    parser.add_argument("--metric-weight", type=float, default=0.05)
    parser.add_argument("--quality-weight", type=float, default=1.0)
    parser.add_argument("--exposure-weight", type=float, default=20.0)
    parser.add_argument("--band-weight", type=float, default=2.0)
    parser.add_argument("--detail-weight", type=float, default=4.0)
    parser.add_argument("--grad-weight", type=float, default=3.0)
    parser.add_argument("--ssim-weight", type=float, default=0.5)
    parser.add_argument("--chroma-weight", type=float, default=0.5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--max-clip", type=float, default=0.015)
    parser.add_argument("--max-mli", type=float, default=0.440)
    parser.add_argument("--max-ag-ratio", type=float, default=2.6)
    parser.add_argument("--max-pairs", type=int, default=0, help=">0: smoke test only")
    parser.add_argument(
        "--target-dir",
        default=None,
        help="optional teacher targets (e.g. output/cache/base_train) for distillation",
    )
    args = parser.parse_args()

    train_scratch(
        ROOT,
        data=args.data,
        out_path=args.out,
        width=args.width,
        output_mode=args.output_mode,
        local_scale=args.local_scale,
        epochs=args.epochs,
        stage1=args.stage1,
        ramp=args.ramp,
        metric_weight=args.metric_weight,
        quality_weight=args.quality_weight,
        exposure_weight=args.exposure_weight,
        band_weight=args.band_weight,
        detail_weight=args.detail_weight,
        grad_weight=args.grad_weight,
        ssim_weight=args.ssim_weight,
        chroma_weight=args.chroma_weight,
        batch=args.batch,
        crop=args.crop,
        lr=args.lr,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        val_every=args.val_every,
        max_clip=args.max_clip,
        max_mli=args.max_mli,
        max_ag_ratio=args.max_ag_ratio,
        max_pairs=args.max_pairs,
        target_dir=args.target_dir,
    )


if __name__ == "__main__":
    main()
