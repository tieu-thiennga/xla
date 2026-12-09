#!/usr/bin/env python
"""Evaluate folders with the exact contest metrics and print a comparison table."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.metrics import BEAT_TARGETS, METRIC_NAMES, evaluate_folder  # noqa: E402
from src.utils import save_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--folders",
        nargs="*",
        default=[
            str(ROOT / "data" / "LOL-v2" / "Real_captured" / "Test" / "Low"),
            str(ROOT / "data" / "LOL-v2" / "Real_captured" / "Test" / "Normal"),
            str(ROOT / "output" / "cache" / "base_test"),
            str(ROOT / "output" / "images"),
        ],
    )
    parser.add_argument("--out", default=str(ROOT / "output" / "reports" / "eval_submission.json"))
    args = parser.parse_args()

    labels = {"Low": "Input", "Normal": "GT", "base_test": "HVI base", "images": "Ours (head+guard)"}
    print(
        f"{'method':<22s} {'MLI':>16s} {'CI':>16s} {'E':>16s} {'AG':>16s} {'zbar':>8s}"
    )
    report = {}
    for folder in args.folders:
        p = Path(folder)
        if not p.exists():
            print(f"{p.name:<22s} (missing: {p})")
            continue
        res = evaluate_folder(p)
        label = labels.get(p.name, p.name)
        print(
            f"{label:<22s} "
            f"{res['MLI']:.4f}+-{res['MLI_std']:.4f}  "
            f"{res['CI']:.4f}+-{res['CI_std']:.4f}  "
            f"{res['E']:.4f}+-{res['E_std']:.4f}  "
            f"{res['AG']:.4f}+-{res['AG_std']:.4f}  "
            f"{res['zbar']:+.4f}"
        )
        report[label] = {
            "folder": str(p),
            "n": res["n"],
            "MLI": res["MLI"],
            "CI": res["CI"],
            "E": res["E"],
            "AG": res["AG"],
            "MLI_std": res["MLI_std"],
            "CI_std": res["CI_std"],
            "E_std": res["E_std"],
            "AG_std": res["AG_std"],
            "zbar": res["zbar"],
            "beats": {k: bool(res[k] > BEAT_TARGETS[k]) for k in METRIC_NAMES},
        }

    print("\nBeat-all targets:", {k: round(v, 4) for k, v in BEAT_TARGETS.items()})
    print("AWF zbar reference: +1.4479")
    save_json(args.out, report)
    print(f"\nreport -> {args.out}")


if __name__ == "__main__":
    main()
