#!/usr/bin/env python
"""Render the evaluation JSON as a markdown table with target checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.metrics import BASELINE_TABLE, BEAT_TARGETS, METRIC_NAMES  # noqa: E402


def fmt(v: float, nd: int = 4) -> str:
    return f"{v:.{nd}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=str(ROOT / "output" / "reports" / "eval_submission.json"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    report = json.loads(Path(args.report).read_text())
    lines = []
    lines.append("| Phương pháp | MLI | CI | E | AG | z̄ | Đạt cả 4? |")
    lines.append("|---|---:|---:|---:|---:|---:|:---:|")

    for name, row in report.items():
        cells = []
        ok_all = True
        for k in METRIC_NAMES:
            ok = row[k] > BEAT_TARGETS[k]
            ok_all &= ok
            cells.append(("**" if ok else "") + fmt(row[k]) + ("**" if ok else ""))
        lines.append(
            f"| {name} | " + " | ".join(cells) + f" | {row['zbar']:+.4f} | "
            + ("✅" if ok_all else "—") + " |"
        )

    lines.append("")
    lines.append("| Baseline | MLI | CI | E | AG |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, vals in BASELINE_TABLE.items():
        lines.append("| " + name + " | " + " | ".join(fmt(v) for v in vals) + " |")
    lines.append("")
    lines.append(
        "Targets: "
        + ", ".join(f"{k}>{v:.4f}" for k, v in BEAT_TARGETS.items())
        + ". AWF z̄ = +1.4479."
    )

    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
