#!/usr/bin/env python
"""Build side-by-side comparison figures for the report / defence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.metrics import load_rgb  # noqa: E402


def _label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.rectangle(img, (0, 0), (300, 36), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="*", default=[
        "low00690.png", "low00719.png", "low00727.png",
        "low00771.png", "low00778.png", "low00693.png",
    ])
    parser.add_argument("--out", default=str(ROOT / "output" / "figures"))
    parser.add_argument("--gt", action="store_true", default=True)
    args = parser.parse_args()

    data = ROOT / "data" / "LOL-v2" / "Real_captured" / "Test"
    folders = [
        ("Input", data / "Low"),
        ("HVI base", ROOT / "output" / "cache" / "base_test"),
        ("+ head + guard (ours)", ROOT / "output" / "images"),
        ("GT", data / "Normal"),
    ]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in args.names:
        if not (data / "Low" / name).exists():
            print("skip", name)
            continue
        panels = []
        for label, folder in folders:
            fname = name.replace("low", "normal") if label == "GT" else name
            p = folder / fname
            if not p.exists():
                print("  missing", p)
                continue
            rgb = load_rgb(p)
            panels.append(_label(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), label))
        if len(panels) < 2:
            continue
        # 2 columns x ceil(n/2) rows
        while len(panels) % 2:
            panels.append(np.zeros_like(panels[0]))
        rows = [np.hstack(panels[i : i + 2]) for i in range(0, len(panels), 2)]
        fig = np.vstack(rows)
        dst = out_dir / f"compare_{Path(name).stem}.jpg"
        cv2.imwrite(str(dst), fig, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("wrote", dst)


if __name__ == "__main__":
    main()
