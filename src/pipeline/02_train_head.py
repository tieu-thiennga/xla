#!/usr/bin/env python
"""CLI: train the metric-aware refinement head on cached backbone outputs.

The implementation lives in :func:`src.training.train_head`; the notebook calls
the same function so CLI and notebook stay in sync.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.training import train_head  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "LOL-v2" / "Real_captured"))
    parser.add_argument("--cache", default=str(ROOT / "output" / "cache" / "base_train"))
    parser.add_argument("--out", default=str(ROOT / "output" / "checkpoints" / "refinement_head.pth"))
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--stage1", type=int, default=10, help="reconstruction-only epochs")
    parser.add_argument("--ramp", type=int, default=5, help="epochs to ramp the metric weight")
    parser.add_argument("--metric-weight", type=float, default=0.10)
    parser.add_argument("--quality-weight", type=float, default=1.0)
    parser.add_argument("--band-weight", type=float, default=2.0)
    parser.add_argument("--detail-weight", type=float, default=2.0)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--resume", default=None, help="checkpoint to warm-start from")
    parser.add_argument("--reset-best", action="store_true", help="ignore the resumed val_z")
    parser.add_argument("--max-clip", type=float, default=0.015, help="mean validation clip limit")
    parser.add_argument("--max-mli", type=float, default=0.440, help="mean validation MLI limit")
    parser.add_argument("--max-ag-ratio", type=float, default=2.8,
                        help="max val AG / GT AG allowed for a safe checkpoint")
    parser.add_argument("--max-pairs", type=int, default=0, help=">0: smoke test only")
    args = parser.parse_args()

    train_head(
        ROOT,
        data=args.data,
        cache_dir=args.cache,
        out_path=args.out,
        width=args.width,
        epochs=args.epochs,
        stage1=args.stage1,
        ramp=args.ramp,
        metric_weight=args.metric_weight,
        quality_weight=args.quality_weight,
        band_weight=args.band_weight,
        detail_weight=args.detail_weight,
        batch=args.batch,
        crop=args.crop,
        lr=args.lr,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        val_every=args.val_every,
        resume=args.resume,
        reset_best=args.reset_best,
        max_clip=args.max_clip,
        max_mli=args.max_mli,
        max_ag_ratio=args.max_ag_ratio,
        max_pairs=args.max_pairs,
    )


if __name__ == "__main__":
    main()
