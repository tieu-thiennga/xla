"""Backbone factory shared by the cache / training / inference scripts."""

from __future__ import annotations

from pathlib import Path

import torch

from src.models.hvi import HVIEnhancer
from src.models.retinex import RetinexEnhancer
from src.models.scratch import ScratchEnhancer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HVI_WEIGHTS = ROOT / "output" / "checkpoints" / "HVI_LOLv2_real_best_PSNR.pth"
DEFAULT_SCRATCH_WEIGHTS = ROOT / "output" / "checkpoints" / "scratch_base.pth"
DEFAULT_RETINEX_WEIGHTS = ROOT / "output" / "checkpoints" / "retinex_base.pth"


def build_base(
    kind: str = "hvi",
    weights: str | Path | None = None,
    device: str | torch.device = "cpu",
    alpha: float = 0.8,
):
    """Return an object with ``__call__(x) -> y`` for RGB [0,1] tensors."""
    kind = kind.lower()
    if kind == "hvi":
        return HVIEnhancer(weights or DEFAULT_HVI_WEIGHTS, device=device, alpha=alpha)
    if kind == "scratch":
        return ScratchEnhancer(weights or DEFAULT_SCRATCH_WEIGHTS, device=device)
    if kind == "retinex":
        return RetinexEnhancer(weights or DEFAULT_RETINEX_WEIGHTS, device=device)
    raise ValueError(
        f"unknown backbone kind: {kind!r} (expected 'hvi', 'scratch' or 'retinex')"
    )
