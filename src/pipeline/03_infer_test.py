#!/usr/bin/env python
"""Run the trained refinement head on the 100 test images."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.dataset import list_pairs  # noqa: E402
from src.guard import quality_guard  # noqa: E402
from src.metrics import load_rgb, save_rgb  # noqa: E402
from src.models.refinement import RefinementHead  # noqa: E402
from src.render import apply_global, mean_contrast, denoise, denoise_nlm  # noqa: E402
from src.utils import ensure_dir, get_device, save_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "LOL-v2" / "Real_captured"))
    parser.add_argument("--base", default=str(ROOT / "output" / "cache" / "base_test"))
    parser.add_argument("--checkpoint", default=str(ROOT / "output" / "checkpoints" / "refinement_head.pth"))
    parser.add_argument("--out", default=str(ROOT / "output" / "images"))
    parser.add_argument("--split", default="Test")
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--detail-max", type=float, default=4.5)
    parser.add_argument("--gain-max", type=float, default=1.3)
    parser.add_argument("--transfer-max", type=float, default=3.4)
    parser.add_argument(
        "--sat",
        type=float,
        default=1.0,
        help="post-head saturation multiplier (Retinex branch; 1.0 = off)",
    )
    parser.add_argument(
        "--contrast",
        type=float,
        default=1.0,
        help="post-head mean-preserving contrast (Retinex branch; 1.0 = off)",
    )
    parser.add_argument("--post-gamma", type=float, default=1.0)
    parser.add_argument("--post-contrast", type=float, default=1.0)
    parser.add_argument("--post-clahe", type=float, default=0.0)
    parser.add_argument(
        "--post-clahe-tile",
        type=int,
        default=16,
        help="CLAHE tile grid side; larger = more global equalisation",
    )
    parser.add_argument("--denoise", type=float, default=0.0)
    parser.add_argument(
        "--base-denoise",
        type=float,
        default=0.0,
        help="NLM denoise of the cached base before the head (Retinex branch)",
    )
    parser.add_argument("--no-guard", action="store_true", help="disable the per-image quality guard")
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    pairs = list_pairs(args.data, args.split)
    if args.limit:
        pairs = pairs[: args.limit]

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"WARNING: {ckpt_path} not found; copying HVI base images instead.")
        for _, _, name in tqdm(pairs, ncols=80):
            shutil.copyfile(Path(args.base) / name, out_dir / name)
        return

    device = get_device(args.device)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    width = int(ckpt.get("width", 32))
    model = RefinementHead(
        width=width,
        detail_max=args.detail_max,
        gain_max=args.gain_max,
        transfer_max=args.transfer_max,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"device={device} width={width} val_z={ckpt.get('val_z')} epoch={ckpt.get('epoch')}")

    theta_log = {}
    guard_log = {}
    guarded = 0
    for low_path, _, name in tqdm(pairs, ncols=80):
        low = load_rgb(low_path).astype(np.float32) / 255.0
        base = load_rgb(Path(args.base) / name).astype(np.float32) / 255.0
        if args.base_denoise > 0:
            base = denoise_nlm(base, float(args.base_denoise))
        low_t = torch.from_numpy(low).permute(2, 0, 1).unsqueeze(0).to(device)
        base_t = torch.from_numpy(base).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.inference_mode():
            out, theta = model(base_t, low_t)
        pred = out[0].permute(1, 2, 0).cpu().numpy().clip(0.0, 1.0)
        if abs(args.sat - 1.0) > 1e-4:
            pred = apply_global(
                pred, np.array([1.0, 0.0, 1.0, float(args.sat), 0.0, 0.0, 1.0])
            )
        pred = mean_contrast(pred, float(args.contrast))
        if (
            abs(args.post_gamma - 1.0) > 1e-4
            or abs(args.post_contrast - 1.0) > 1e-4
            or args.post_clahe > 1e-4
        ):
            pred = apply_global(
                pred,
                np.array(
                    [
                        args.post_gamma,
                        0.0,
                        args.post_contrast,
                        1.0,
                        0.0,
                        args.post_clahe,
                        1.0,
                    ]
                ),
                clahe_tile=int(args.post_clahe_tile),
            )
        pred = denoise(pred, float(args.denoise))
        if not args.no_guard:
            pred, alpha, before, after = quality_guard(pred, base)
            if alpha < 1.0:
                guarded += 1
                guard_log[name] = {
                    "alpha": alpha,
                    "before": before,
                    "after": after,
                }
        rgb = (pred * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
        save_rgb(out_dir / name, rgb)
        theta_log[name] = theta[0].cpu().tolist()

    save_json(out_dir.parent / "reports" / "head_theta.json", theta_log)
    if guard_log:
        save_json(out_dir.parent / "reports" / "guard_log.json", guard_log)
    print(f"saved {len(pairs)} images -> {out_dir} (guard adjusted {guarded})")


if __name__ == "__main__":
    main()
