#!/usr/bin/env python
"""Sweep the head's detail/gain/transfer caps on the held-out validation split.

The checkpoint was trained with wider caps (detail 1.2, gain 3.0, transfer 4.0);
the v2 architecture narrows them (0.9/1.6/1.5) and adds a median band-pass
detail source.  This script re-activates the learned maps gradually and reports
metrics + quality diagnostics, so we can choose the best defensible operating
point without retraining.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.dataset import list_pairs, split_train_val  # noqa: E402
from src.metrics import compute_metrics, load_rgb, zbar  # noqa: E402
from src.models.refinement import RefinementHead  # noqa: E402
from src.tto import _measure  # noqa: E402
from src.utils import get_device, save_json  # noqa: E402

CONFIGS = [
    (0.9, 1.6, 1.5),
    (0.9, 1.8, 1.8),
    (0.9, 2.0, 2.0),
    (1.0, 2.0, 2.2),
    (1.0, 2.2, 2.4),
    (1.1, 2.2, 2.6),
    (1.2, 2.4, 2.8),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "LOL-v2" / "Real_captured"))
    parser.add_argument("--cache", default=str(ROOT / "output" / "cache" / "base_train"))
    parser.add_argument("--checkpoint", default=str(ROOT / "output" / "checkpoints" / "refinement_head.pth"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=str(ROOT / "output" / "reports" / "cap_sweep_val.json"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    device = get_device(args.device)
    pairs = split_train_val(list_pairs(args.data, "Train"), val_every=8)[1]
    if args.limit:
        pairs = pairs[: args.limit]
    base_dir = Path(args.cache)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = RefinementHead(width=int(ckpt.get("width", 32))).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"checkpoint {args.checkpoint} epoch={ckpt.get('epoch')} n={len(pairs)}")

    gt_rows = []
    for _, gt_path, _ in pairs:
        gt_rows.append(compute_metrics(load_rgb(gt_path)))
    gt_mean = np.mean(gt_rows, axis=0)
    print(f"GT: MLI {gt_mean[0]:.3f} CI {gt_mean[1]:.3f} E {gt_mean[2]:.3f} AG {gt_mean[3]:.3f}")

    results = []
    header = (
        f"{'detail':>6s} {'gain':>5s} {'trans':>5s} | {'zbar':>7s} "
        f"{'MLI':>6s} {'CI':>6s} {'E':>6s} {'AG':>6s} | "
        f"{'clip%':>6s} {'near%':>6s} {'noise':>7s} {'halo':>6s} {'AGx':>5s}"
    )
    print(header)
    for detail, gain, transfer in CONFIGS:
        model.detail_max = detail
        model.gain_max = gain
        model.transfer_max = transfer
        rows = []
        for low_path, gt_path, name in pairs:
            low = load_rgb(low_path).astype(np.float32) / 255.0
            base = load_rgb(base_dir / name).astype(np.float32) / 255.0
            low_t = torch.from_numpy(low).permute(2, 0, 1).unsqueeze(0).to(device)
            base_t = torch.from_numpy(base).permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.inference_mode():
                out, _ = model(base_t, low_t)
            pred = out[0].permute(1, 2, 0).cpu().numpy().clip(0.0, 1.0)
            rgb8 = (pred * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
            metrics = compute_metrics(rgb8)
            _, clip, near, noise, halo, color = _measure(pred, base)
            rows.append(
                {
                    "name": name,
                    "metrics": metrics.tolist(),
                    "zbar": zbar(metrics),
                    "clip": float(clip),
                    "near": float(near),
                    "noise": float(noise),
                    "halo": float(halo),
                    "color": float(color),
                }
            )
        m = np.mean([r["metrics"] for r in rows], axis=0)
        z = float(np.mean([r["zbar"] for r in rows]))
        clip = float(np.mean([r["clip"] for r in rows]))
        near = float(np.mean([r["near"] for r in rows]))
        noise = float(np.mean([r["noise"] for r in rows]))
        halo = float(np.mean([r["halo"] for r in rows]))
        agx = float(m[3] / max(gt_mean[3], 1e-6))
        print(
            f"{detail:6.2f} {gain:5.2f} {transfer:5.2f} | {z:+7.3f} "
            f"{m[0]:6.3f} {m[1]:6.3f} {m[2]:6.3f} {m[3]:6.3f} | "
            f"{100 * clip:6.2f} {100 * near:6.2f} {noise:7.4f} {halo:6.4f} {agx:5.2f}"
        )
        results.append(
            {
                "detail_max": detail,
                "gain_max": gain,
                "transfer_max": transfer,
                "zbar": z,
                "metrics": {
                    "MLI": float(m[0]),
                    "CI": float(m[1]),
                    "E": float(m[2]),
                    "AG": float(m[3]),
                },
                "clip": clip,
                "near": near,
                "noise": noise,
                "halo": halo,
                "ag_ratio": agx,
                "rows": rows,
            }
        )

    save_json(args.out, {"checkpoint": args.checkpoint, "gt": gt_mean.tolist(), "results": results})
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
