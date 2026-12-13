#!/usr/bin/env python
"""Tune the head operating point on the held-out validation split.

The head checkpoint does not store ``detail_max`` / ``gain_max`` /
``transfer_max``; they are inference-time knobs.  This script sweeps them on
the 87 validation images (every 8th Train image) and reports the safest
configuration that maximises z-bar.  The 100 Test images are never touched.

Usage:
    python src/pipeline/12_tune_retinex.py \
        --cache output/cache/retinex_train \
        --checkpoint output/checkpoints/refinement_head_retinex.pth \
        --out output/reports/tune_retinex.json
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.dataset import CachedPairDataset, list_pairs, split_train_val  # noqa: E402
from src.guard import quality_guard  # noqa: E402
from src.metrics import compute_metrics, zbar  # noqa: E402
from src.models.refinement import RefinementHead  # noqa: E402
from src.render import apply_global, mean_contrast, denoise, denoise_nlm  # noqa: E402
from src.tto import _measure  # noqa: E402
from src.utils import get_device, save_json, seed_all  # noqa: E402


def _floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


@torch.inference_mode()
def evaluate(
    model: RefinementHead,
    loader: DataLoader,
    device: torch.device,
    use_guard: bool,
    sat: float = 1.0,
    contrast: float = 1.0,
    post_gamma: float = 1.0,
    post_contrast: float = 1.0,
    post_clahe: float = 0.0,
    post_clahe_tile: int = 16,
    denoise_strength: float = 0.0,
    base_denoise: float = 0.0,
) -> dict:
    model.eval()
    metrics, quality = [], []
    guarded = 0
    for low, base, _gt, _name in loader:
        low_t = low.to(device)
        base_np = base[0].permute(1, 2, 0).numpy().clip(0.0, 1.0)
        if base_denoise > 0:
            base_np = denoise_nlm(base_np, float(base_denoise))
        base_t = torch.from_numpy(base_np).permute(2, 0, 1)[None].float().to(device)
        out, _ = model(base_t, low_t)
        pred = out[0].permute(1, 2, 0).cpu().numpy().clip(0.0, 1.0)
        if abs(sat - 1.0) > 1e-4:
            pred = apply_global(
                pred, np.array([1.0, 0.0, 1.0, float(sat), 0.0, 0.0, 1.0])
            )
        pred = mean_contrast(pred, float(contrast))
        if (
            abs(post_gamma - 1.0) > 1e-4
            or abs(post_contrast - 1.0) > 1e-4
            or post_clahe > 1e-4
        ):
            pred = apply_global(
                pred,
                np.array([post_gamma, 0.0, post_contrast, 1.0, 0.0, post_clahe, 1.0]),
                clahe_tile=int(post_clahe_tile),
            )
        pred = denoise(pred, float(denoise_strength))
        if use_guard:
            pred, alpha, _before, _after = quality_guard(pred, base_np)
            if alpha < 1.0:
                guarded += 1
        rgb = (pred * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
        metrics.append(compute_metrics(rgb))
        _m, clip, near, noise, halo, color = _measure(pred, base_np)
        quality.append([clip, near, noise, halo, color])

    mean = np.mean(metrics, axis=0)
    q = np.mean(quality, axis=0)
    return {
        "metrics": mean.tolist(),
        "zbar": float(zbar(mean)),
        "clip": float(q[0]),
        "near": float(q[1]),
        "noise": float(q[2]),
        "halo": float(q[3]),
        "color": float(q[4]),
        "guarded": int(guarded),
        "n": len(loader),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "LOL-v2" / "Real_captured"))
    parser.add_argument("--cache", default=str(ROOT / "output" / "cache" / "retinex_train"))
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "output" / "checkpoints" / "refinement_head_retinex.pth"),
    )
    parser.add_argument("--out", default=str(ROOT / "output" / "reports" / "tune_retinex.json"))
    parser.add_argument("--details", default="8,10,12,14")
    parser.add_argument("--gains", default="1.60,1.75,1.85,1.95")
    parser.add_argument("--transfers", default="3.6,4.0,4.4,4.8")
    parser.add_argument(
        "--sats",
        default="1.0",
        help="comma list of post-head saturation multipliers (Retinex branch)",
    )
    parser.add_argument(
        "--contrasts",
        default="1.0",
        help="comma list of post-head mean-preserving contrast values",
    )
    parser.add_argument(
        "--post-gammas",
        default="1.0",
        help="comma list of post-render gamma values (apply_global)",
    )
    parser.add_argument(
        "--post-contrasts",
        default="1.0",
        help="comma list of post-render contrast values (apply_global)",
    )
    parser.add_argument(
        "--post-clahes",
        default="0.0",
        help="comma list of post-render CLAHE clip limits (0 = off)",
    )
    parser.add_argument(
        "--post-clahe-tiles",
        default="16",
        help="comma list of CLAHE tile grid sides (larger = more global)",
    )
    parser.add_argument(
        "--denoises",
        default="0.0",
        help="comma list of bilateral denoise strengths (0 = off)",
    )
    parser.add_argument("--base-denoise", type=float, default=0.0,
                        help="NLM denoise of the cached base before the head")
    parser.add_argument("--val-every", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="limit validation images (quick test)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-guard", action="store_true", help="evaluate without the quality guard")
    parser.add_argument("--max-clip", type=float, default=0.02)
    parser.add_argument("--max-near", type=float, default=0.08)
    parser.add_argument("--max-noise", type=float, default=0.030)
    parser.add_argument("--max-halo", type=float, default=0.16)
    parser.add_argument("--max-color", type=float, default=0.030)
    parser.add_argument("--max-mli", type=float, default=0.46)
    args = parser.parse_args()

    seed_all(42)
    device = get_device(args.device)
    print("device:", device)

    pairs = list_pairs(args.data, "Train")
    _train_pairs, val_pairs = split_train_val(pairs, val_every=args.val_every)
    if args.limit:
        val_pairs = val_pairs[: args.limit]
    print(f"validation images: {len(val_pairs)}  cache={args.cache}")

    loader = DataLoader(
        CachedPairDataset(val_pairs, args.cache, crop=0, train=False),
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
    )

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    width = int(ckpt.get("width", 32))
    model = RefinementHead(width=width, project=True).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"head width={width} epoch={ckpt.get('epoch')} val_z={ckpt.get('val_z')}")

    rows = []
    combos = list(
        itertools.product(
            _floats(args.details),
            _floats(args.gains),
            _floats(args.transfers),
            _floats(args.sats),
            _floats(args.contrasts),
            _floats(args.post_gammas),
            _floats(args.post_contrasts),
            _floats(args.post_clahes),
            _floats(args.post_clahe_tiles),
            _floats(args.denoises),
        )
    )
    for detail, gain, transfer, sat, contrast, pg, pc, pcl, ptile, dn in tqdm(
        combos, ncols=80, desc="operating points"
    ):
        model.detail_max = float(detail)
        model.gain_max = float(gain)
        model.transfer_max = float(transfer)
        res = evaluate(
            model,
            loader,
            device,
            use_guard=not args.no_guard,
            sat=float(sat),
            contrast=float(contrast),
            post_gamma=float(pg),
            post_contrast=float(pc),
            post_clahe=float(pcl),
            post_clahe_tile=int(ptile),
            denoise_strength=float(dn),
            base_denoise=float(args.base_denoise),
        )
        safe = (
            res["clip"] <= args.max_clip
            and res["near"] <= args.max_near
            and res["noise"] <= args.max_noise
            and res["halo"] <= args.max_halo
            and res["color"] <= args.max_color
            and res["metrics"][0] <= args.max_mli
        )
        row = {
            "detail_max": float(detail),
            "gain_max": float(gain),
            "transfer_max": float(transfer),
            "sat": float(sat),
            "contrast": float(contrast),
            "post_gamma": float(pg),
            "post_contrast": float(pc),
            "post_clahe": float(pcl),
            "post_clahe_tile": int(ptile),
            "denoise": float(dn),
            "safe": bool(safe),
            **res,
        }
        rows.append(row)
        m = res["metrics"]
        print(
            f"detail={detail:>4.1f} gain={gain:.2f} transfer={transfer:.1f} "
            f"sat={sat:.2f} con={contrast:.2f} pg={pg:.2f} pc={pc:.2f} pcl={pcl:.2f} "
            f"tile={int(ptile)} dn={dn:.2f} | "
            f"z={res['zbar']:+.3f} MLI={m[0]:.3f} CI={m[1]:.3f} E={m[2]:.3f} AG={m[3]:.4f} | "
            f"clip={res['clip'] * 100:.2f}% near={res['near'] * 100:.2f}% "
            f"noise={res['noise']:.4f} halo={res['halo']:.4f} color={res['color']:.4f} "
            f"guard={res['guarded']} {'OK' if safe else 'REJECT'}"
        )

    rows.sort(key=lambda r: (r["safe"], r["zbar"]), reverse=True)
    best = rows[0] if rows else None
    save_json(args.out, {"best": best, "rows": rows})
    print(f"\nbest -> detail={best['detail_max']} gain={best['gain_max']} "
          f"transfer={best['transfer_max']} sat={best['sat']} con={best['contrast']} "
          f"pg={best['post_gamma']} pc={best['post_contrast']} pcl={best['post_clahe']} "
          f"tile={best.get('post_clahe_tile', 16)} dn={best.get('denoise', 0.0)} "
          f"z={best['zbar']:+.4f} safe={best['safe']}")
    print(f"report -> {args.out}")


if __name__ == "__main__":
    main()
