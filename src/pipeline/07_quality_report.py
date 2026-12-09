#!/usr/bin/env python
"""Report visual-quality diagnostics (clipping, noise, halo, colour shift)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.metrics import load_rgb  # noqa: E402
from src.tto import _measure  # noqa: E402
from src.utils import save_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--base", default=str(ROOT / "output" / "cache" / "base_test"))
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    folder = Path(args.folder)
    base_dir = Path(args.base)
    rows = []
    for f in sorted(folder.glob("*.png")):
        rgb = load_rgb(f).astype(np.float32) / 255.0
        base_path = base_dir / f.name
        base = load_rgb(base_path).astype(np.float32) / 255.0 if base_path.exists() else None
        m, clip, near, noise, halo, color = _measure(rgb, base)
        rows.append(
            {
                "name": f.name,
                "MLI": float(m[0]),
                "CI": float(m[1]),
                "E": float(m[2]),
                "AG": float(m[3]),
                "clip": float(clip),
                "near": float(near),
                "noise": float(noise),
                "halo": float(halo),
                "color": float(color),
            }
        )

    def mean(key: str) -> float:
        return float(np.mean([r[key] for r in rows]))

    print(f"{folder}  n={len(rows)}")
    print(
        f"  clip={mean('clip') * 100:.2f}%  near={mean('near') * 100:.2f}%  "
        f"noise={mean('noise'):.4f}  halo={mean('halo'):.4f}  color={mean('color'):.4f}"
    )
    for key in ("clip", "near", "noise", "halo", "color"):
        worst = sorted(rows, key=lambda r: r[key], reverse=True)[: args.top]
        print(f"  worst {key}: " + ", ".join(f"{r['name']}={r[key]:.4f}" for r in worst))

    if args.out:
        save_json(args.out, {"folder": str(folder), "rows": rows})
        print(f"report -> {args.out}")


if __name__ == "__main__":
    main()
