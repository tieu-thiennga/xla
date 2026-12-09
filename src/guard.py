"""Per-image quality guard for head-only inference.

The refinement head is trained with metric bands and quality penalties, but a
few test images can still land outside the safe region (strong sensor noise,
already-clipped walls, ...).  This guard measures the same diagnostics used by
the TTO and, only when a budget is violated, blends the head output back
towards the HVI base with the smallest reduction that satisfies the budgets.
Most images are untouched.
"""

from __future__ import annotations

import numpy as np

from src.tto import _measure

# Per-image budgets.  They are deliberately tighter than the training averages
# because a single blown-out image is enough to make the submission look bad.
CLIP_MAX = 0.02
NEAR_MAX = 0.08
NOISE_ABS = 0.030
NOISE_RATIO = 2.5
# Halo is measured as |3x3 box - pixel| on edge pixels.  Values around 0.10
# are visually clean for this dataset (verified on the worst images), so the
# upper bound is set a little above that to avoid blending useful detail away.
HALO_ABS = 0.16
HALO_RATIO = 2.2
COLOR_MAX = 0.030
MLI_MAX = 0.46


def _diagnose(rgb: np.ndarray, base: np.ndarray) -> dict[str, float]:
    m, clip, near, noise, halo, color = _measure(rgb, base)
    return {
        "MLI": float(m[0]),
        "CI": float(m[1]),
        "E": float(m[2]),
        "AG": float(m[3]),
        "clip": float(clip),
        "near": float(near),
        "noise": float(noise),
        "halo": float(halo),
        "color": float(color),
    }


def _ok(d: dict[str, float], base_d: dict[str, float]) -> bool:
    return (
        d["clip"] <= max(CLIP_MAX, base_d["clip"] + 0.01)
        and d["near"] <= max(NEAR_MAX, base_d["near"] + 0.03)
        and d["noise"] <= max(NOISE_ABS, NOISE_RATIO * base_d["noise"])
        and d["halo"] <= max(HALO_ABS, HALO_RATIO * base_d["halo"])
        and d["color"] <= COLOR_MAX
        and d["MLI"] <= MLI_MAX
    )


def quality_guard(
    rgb: np.ndarray, base: np.ndarray
) -> tuple[np.ndarray, float, dict[str, float], dict[str, float]]:
    """Return (guarded RGB, blend alpha, diagnostics before, after).

    ``rgb`` and ``base`` are float32 RGB in [0, 1].  A result is a convex
    combination ``base + alpha * (rgb - base)``; alpha=1 means no change.
    """
    rgb = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    base = np.clip(base.astype(np.float32), 0.0, 1.0)
    base_d = _diagnose(base, base)
    before = _diagnose(rgb, base)
    if _ok(before, base_d):
        return rgb, 1.0, before, before

    # Find the largest alpha (least change from the head) that is safe.
    for alpha in np.linspace(0.95, 0.0, 20):
        cand = np.clip(base + alpha * (rgb - base), 0.0, 1.0)
        d = _diagnose(cand, base)
        if _ok(d, base_d):
            return cand, float(alpha), before, d
    return base, 0.0, before, base_d
