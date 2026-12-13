#!/usr/bin/env python
"""Unified training entry point.

Usage:
    python train.py head      [options]   # refinement head on cached backbone
    python train.py scratch   [options]   # from-scratch U-Net backbone (no pretrained)
    python train.py retinex   [options]   # Retinex + CNN backbone (no pretrained)
    python train.py head --help           # see all options

The implementation lives in ``src/pipeline/``.  This wrapper keeps the project
root clean while giving one obvious training command.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGETS = {
    "head": ROOT / "src" / "pipeline" / "02_train_head.py",
    "scratch": ROOT / "src" / "pipeline" / "10_train_scratch.py",
    "retinex": ROOT / "src" / "pipeline" / "11_train_retinex.py",
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print(__doc__)
        return 0
    mode = sys.argv[1]
    if mode not in TARGETS:
        print(f"unknown mode {mode!r}; choose from: {', '.join(TARGETS)}", file=sys.stderr)
        return 2
    return subprocess.call([sys.executable, str(TARGETS[mode]), *sys.argv[2:]])


if __name__ == "__main__":
    raise SystemExit(main())
