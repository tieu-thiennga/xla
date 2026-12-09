#!/usr/bin/env python
"""Validate the metric implementation against the brief's Input row."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.metrics import (  # noqa: E402
    BEAT_TARGETS,
    METRIC_NAMES,
    MU,
    SIGMA,
    evaluate_folder,
    format_row,
    zbar,
)


def main() -> None:
    data = ROOT / "data" / "LOL-v2" / "Real_captured"
    print("Baseline statistics used for z-score (5 methods, Input excluded):")
    for name, mu, sd in zip(METRIC_NAMES, MU, SIGMA):
        print(f"  {name:4s} mu={mu:.5f}  sigma={sd:.5f}")
    print("\nBeat-all targets:", {k: round(v, 4) for k, v in BEAT_TARGETS.items()})
    print()

    folders = [
        ("Input", data / "Test" / "Low"),
        ("GT", data / "Test" / "Normal"),
        ("HVI base", ROOT / "output" / "cache" / "base_test"),
    ]
    input_res = None
    for label, folder in folders:
        if not Path(folder).exists():
            continue
        res = evaluate_folder(folder)
        if label == "Input":
            input_res = res
        print(format_row(label, res))
        print(
            f"    SD: MLI={res['MLI_std']:.4f} CI={res['CI_std']:.4f} "
            f"E={res['E_std']:.4f} AG={res['AG_std']:.4f}"
        )

    if input_res is None:
        raise SystemExit("Input folder missing; cannot validate the metric implementation")
    brief_input = {"MLI": 0.0500, "CI": 0.0443, "E": 4.5533, "AG": 0.0129}
    print("\nBrief Input row:", brief_input)
    err = max(abs(input_res[k] - v) for k, v in brief_input.items())
    print(f"Max absolute difference vs brief: {err:.5f} (expected < 1e-3)")
    if err > 1e-3:
        raise SystemExit("Metric implementation does not match the brief")


if __name__ == "__main__":
    main()
