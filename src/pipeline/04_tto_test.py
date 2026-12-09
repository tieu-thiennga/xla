#!/usr/bin/env python
"""Run per-image CMA-ES test-time optimisation on the head outputs."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.tto import TTOConfig, run_folder  # noqa: E402
from src.utils import save_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(ROOT / "output" / "images"))
    parser.add_argument("--base", default=str(ROOT / "output" / "cache" / "base_test"))
    parser.add_argument("--out", default=str(ROOT / "output" / "ablation" / "tto"))
    parser.add_argument("--iterations", type=int, default=45)
    parser.add_argument("--popsize", type=int, default=8)
    parser.add_argument("--sigma0", type=float, default=0.18)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", choices=["safe", "balanced", "final", "max"], default="safe")
    parser.add_argument("--clip-limit", type=float, default=None)
    parser.add_argument("--mli-cap", type=float, default=None)
    parser.add_argument("--hinge-weight", type=float, default=None)
    parser.add_argument("--quality-scale", type=float, default=None,
                        help="multiply the quality penalties (1 = profile default)")
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--tag", default="final")
    args = parser.parse_args()

    from src.render import PROFILES

    prof = PROFILES[args.profile]
    presets = {
        "safe": dict(clip_limit=0.008, near_limit=0.020, mli_cap=0.450, ci_cap=0.240,
                     ag_cap=0.170, hinge_weight=2.5, noise_ratio=1.4, halo_ratio=1.2,
                     color_limit=0.015),
        "balanced": dict(clip_limit=0.012, near_limit=0.025, mli_cap=0.470, ci_cap=0.250,
                         ag_cap=0.180, hinge_weight=2.5, noise_ratio=1.6, halo_ratio=1.25,
                         color_limit=0.020),
        "final": dict(clip_limit=0.015, near_limit=0.030, mli_cap=0.465, ci_cap=0.250,
                      ag_cap=0.190, hinge_weight=2.5, noise_ratio=1.5, halo_ratio=1.25,
                      color_limit=0.020),
        "max": dict(clip_limit=0.020, near_limit=0.030, mli_cap=0.500, ci_cap=0.270,
                    ag_cap=0.200, hinge_weight=2.0, noise_ratio=1.8, halo_ratio=1.4,
                    color_limit=0.025),
    }[args.profile]
    if args.clip_limit is not None:
        presets["clip_limit"] = args.clip_limit
    if args.mli_cap is not None:
        presets["mli_cap"] = args.mli_cap
    if args.hinge_weight is not None:
        presets["hinge_weight"] = args.hinge_weight
    qs = args.quality_scale if args.quality_scale is not None else 1.0
    cfg = TTOConfig(
        iterations=args.iterations,
        popsize=args.popsize,
        sigma0=args.sigma0,
        seed=args.seed,
        use_clahe=not args.no_clahe,
        workers=args.workers,
        param_low=prof["low"],
        param_high=prof["high"],
        **presets,
    )
    if qs != 1.0:
        cfg.clip_weight *= qs
        cfg.near_weight *= qs
        cfg.mli_weight *= qs
        cfg.noise_weight *= qs
        cfg.halo_weight *= qs
        cfg.color_weight *= qs
    t0 = time.time()
    results = run_folder(args.input, args.base, args.out, cfg)
    dt = time.time() - t0

    save_json(Path(args.out).parent / "reports" / f"tto_{args.tag}.json", results)
    n = len(results)
    mean_z = sum(r["zbar"] for r in results) / max(n, 1)
    mean_clip = sum(r["clip"] for r in results) / max(n, 1)
    print(f"TTO done: {n} images in {dt:.1f}s ({dt / max(n, 1):.2f}s/img)")
    print(f"mean zbar={mean_z:+.3f}  mean clip={mean_clip * 100:.2f}%")
    for name in ["MLI", "CI", "E", "AG"]:
        mean_m = sum(r["metrics"][name] for r in results) / max(n, 1)
        print(f"  {name}: {mean_m:.4f}")
    print(f"results -> {Path(args.out).parent / f'tto_{args.tag}.json'}")


if __name__ == "__main__":
    main()
