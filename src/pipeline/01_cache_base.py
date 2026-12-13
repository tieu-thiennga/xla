#!/usr/bin/env python
"""Run a backbone once and cache the enhanced base images for train/test.

Caching is the key M1-Pro optimisation: the fixed HVI checkpoint runs for
~0.16 s per 600x400 image, so the whole dataset is processed in a few minutes.
The small refinement head can then be trained for many epochs without ever
running the backbone again.  The same cache script works for the from-scratch
U-Net and Retinex-CNN branches via ``--kind``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.dataset import list_pairs  # noqa: E402
from src.metrics import load_rgb, save_rgb  # noqa: E402
from src.models.factory import build_base  # noqa: E402
from src.utils import get_device  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "LOL-v2" / "Real_captured"))
    parser.add_argument("--kind", default="hvi", choices=["hvi", "scratch", "retinex"])
    parser.add_argument("--weights", default=None)
    parser.add_argument("--out", default=str(ROOT / "output" / "cache"))
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--split", default="both", choices=["both", "Train", "Test"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    device = get_device(args.device)
    print("device:", device)
    model = build_base(args.kind, args.weights, device=device, alpha=args.alpha)

    out_root = Path(args.out)
    prefix = "base" if args.kind == "hvi" else args.kind
    jobs = [("Train", out_root / f"{prefix}_train"), ("Test", out_root / f"{prefix}_test")]
    if args.split != "both":
        jobs = [job for job in jobs if job[0] == args.split]
    for split, out_dir in jobs:
        out_dir.mkdir(parents=True, exist_ok=True)
        pairs = list_pairs(args.data, split)
        print(f"{split}: {len(pairs)} images -> {out_dir}")
        t0 = time.time()
        done = 0
        for low_path, _, name in tqdm(pairs, ncols=80):
            dst = out_dir / name
            if dst.exists() and not args.overwrite:
                continue
            rgb = load_rgb(low_path)
            x = torch.from_numpy(rgb.astype(np.float32) / 255.0)
            x = x.permute(2, 0, 1).unsqueeze(0)
            y = model(x)[0].permute(1, 2, 0).cpu().numpy()
            save_rgb(dst, np.clip(y, 0.0, 1.0))
            done += 1
        dt = time.time() - t0
        print(f"  cached {done} images in {dt:.1f}s ({dt / max(len(pairs), 1):.2f}s/img)")


if __name__ == "__main__":
    main()
