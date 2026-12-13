#!/usr/bin/env python
"""CLI: train the Retinex-inspired U-Net backbone (no pretrained weights).

The model uses a fixed smooth illumination prior and learns only a bounded
illumination exponent + reflectance residual.  It is a pure CNN (no
transformer), and its output is consumed by the same refinement head + quality
guard as the HVI and scratch branches.

Usage (M1 Pro, ~30-45 min for the default 60 epoch run):
    python train.py retinex --epochs 60 --stage1 20

Quick screening run (~15-20 min on M1):
    python train.py retinex --width 16 --epochs 30 --stage1 10 --crop 192
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.training import train_retinex  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "LOL-v2" / "Real_captured"))
    parser.add_argument("--out", default=str(ROOT / "output" / "checkpoints" / "retinex_base.pth"))
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--gamma0", type=float, default=0.45)
    parser.add_argument("--out-scale", type=float, default=0.40)
    parser.add_argument("--illum-kernel", type=int, default=15)
    parser.add_argument("--feature-smooth", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--stage1", type=int, default=20, help="reconstruction-only epochs")
    parser.add_argument("--ramp", type=int, default=5)
    parser.add_argument("--metric-weight", type=float, default=0.08)
    parser.add_argument("--quality-weight", type=float, default=1.0)
    parser.add_argument("--exposure-weight", type=float, default=20.0)
    parser.add_argument("--band-weight", type=float, default=2.0)
    parser.add_argument("--detail-weight", type=float, default=4.0)
    parser.add_argument("--grad-weight", type=float, default=3.0)
    parser.add_argument("--ssim-weight", type=float, default=0.5)
    parser.add_argument("--chroma-weight", type=float, default=0.5)
    parser.add_argument("--delta-weight", type=float, default=0.005)
    parser.add_argument(
        "--noise-weight",
        type=float,
        default=0.0,
        help="flat-region high-frequency penalty; targets gamma-amplified grain",
    )
    parser.add_argument(
        "--init",
        default=None,
        help="optional backbone checkpoint to fine-tune from",
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--max-clip", type=float, default=0.015)
    parser.add_argument("--max-mli", type=float, default=0.440)
    parser.add_argument("--max-ag-ratio", type=float, default=2.8)
    parser.add_argument("--max-pairs", type=int, default=0, help=">0: smoke test only")
    args = parser.parse_args()

    train_retinex(
        ROOT,
        data=args.data,
        out_path=args.out,
        width=args.width,
        gamma0=args.gamma0,
        out_scale=args.out_scale,
        illum_kernel=args.illum_kernel,
        feature_smooth=args.feature_smooth,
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
        delta_weight=args.delta_weight,
        noise_weight=args.noise_weight,
        init_path=args.init,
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
    )


if __name__ == "__main__":
    main()
