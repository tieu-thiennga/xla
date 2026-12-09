"""Contest metrics for the low-light image enhancement competition.

All four metrics are no-reference and higher-is-better:
    MLI : mean light intensity  = mean(L*) in [0, 1]
    CI  : contrast index        = population std of L*
    E   : entropy               = Shannon entropy (base 2) of the 256-bin
                                  histogram of the 8-bit L* channel
    AG  : average gradient      = mean gradient magnitude of float L*
                                  (forward differences)

L* is the CIELAB lightness channel (standard sRGB -> XYZ -> L*), not OpenCV's
Rec.601 grey.  This reproduces the brief's Input row exactly: MLI=0.0500,
CI=0.0443, E=4.5533, AG=0.0129.

The implementation follows the formulas in the accompanying thesis
(USTH / Dinh & Nguyen) and the contest brief.  Images are quantised to 8 bit
before the histogram / gradient are computed, exactly like a saved PNG will be
scored by the organisers.

The z-score uses the five reference methods published in the brief
(CLAHE, AGCWD, RRM, SDD, AWF), *excluding* Input.  Population standard
deviation is used, matching the published z-bar values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import cv2
import numpy as np

METRIC_NAMES = ("MLI", "CI", "E", "AG")

# Table 1 of the contest brief: method -> [MLI, CI, E, AG]
BASELINE_TABLE: dict[str, list[float]] = {
    "AWF":    [0.3317, 0.1963, 7.2184, 0.1052],
    "AGCWD":  [0.2259, 0.2085, 6.8703, 0.0793],
    "SDD":    [0.2425, 0.1192, 6.5764, 0.0240],
    "CLAHE":  [0.1948, 0.1273, 6.4399, 0.0647],
    "RRM":    [0.2724, 0.0922, 6.2910, 0.0207],
}

# Best value of each column over the reference methods.  Beating all four
# means beating every baseline on every metric, which guarantees rank 1.
BEAT_TARGETS: dict[str, float] = {
    name: max(row[i] for row in BASELINE_TABLE.values())
    for i, name in enumerate(METRIC_NAMES)
}


def _baseline_stats() -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(list(BASELINE_TABLE.values()), dtype=np.float64)
    mu = values.mean(axis=0)
    sigma = values.std(axis=0)  # population SD (ddof=0)
    return mu, sigma


MU, SIGMA = _baseline_stats()

# Targets used by the optimiser.  A tiny margin above the best baseline
# avoids floating-point ties after 8-bit quantisation.
OPT_TARGETS = np.array(
    [
        BEAT_TARGETS["MLI"] + 0.004,
        BEAT_TARGETS["CI"] + 0.004,
        BEAT_TARGETS["E"] + 0.02,
        BEAT_TARGETS["AG"] + 0.004,
    ],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# Image loading / colour conversion
# ---------------------------------------------------------------------------
def load_rgb(path: str | Path) -> np.ndarray:
    """Load an image as uint8 RGB (H, W, 3)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb(path: str | Path, rgb: np.ndarray) -> None:
    """Save an RGB float [0,1] or uint8 image as PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def rgb_to_gray_u8(rgb: np.ndarray) -> np.ndarray:
    """8-bit CIE L* channel, the definition used by the contest.

    The organisers compute the four metrics on the L* channel of CIELAB
    (sRGB -> XYZ -> L*), not on OpenCV's Rec.601 grey.  This was verified
    against the published Input row of the brief: MLI=0.0500, CI=0.0443,
    E=4.5533, AG=0.0129.
    """
    if rgb.dtype != np.uint8:
        raise TypeError("rgb_to_gray_u8 expects uint8 input")
    L = lab_l_float(rgb)
    return np.clip(L + 0.5, 0, 255).astype(np.uint8)


def lab_l_float(rgb: np.ndarray) -> np.ndarray:
    """CIELAB L* in [0, 255] as float64 (standard sRGB, D65)."""
    c = rgb.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]
    f = np.where(y > 0.008856, np.cbrt(y), 7.787 * y + 16.0 / 116.0)
    return (116.0 * f - 16.0) * 2.55


def gray_float(rgb: np.ndarray) -> np.ndarray:
    """L* channel in [0, 1] (float64), matching the metric definition."""
    return lab_l_float(rgb) / 255.0


# ---------------------------------------------------------------------------
# Individual metrics
# ---------------------------------------------------------------------------
def entropy(gray_u8: np.ndarray) -> float:
    hist = np.bincount(gray_u8.ravel(), minlength=256)[:256].astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0.0]
    return float(-(p * np.log2(p)).sum())


def average_gradient(gray: np.ndarray) -> float:
    """Mean gradient magnitude with forward differences.

    gx(i,j) = I(i+1,j) - I(i,j)
    gy(i,j) = I(i,j+1) - I(i,j)
    AG = mean(sqrt(gx^2 + gy^2)) over the valid (H-1, W-1) region.
    """
    gx = gray[1:, :] - gray[:-1, :]
    gy = gray[:, 1:] - gray[:, :-1]
    gx = gx[:, :-1]
    gy = gy[:-1, :]
    return float(np.sqrt(gx * gx + gy * gy).mean())


def compute_metrics(rgb: np.ndarray) -> np.ndarray:
    """Return [MLI, CI, E, AG] for a uint8 RGB image.

    MLI/CI/AG use the float L* channel (0..255); E uses the 8-bit rounded
    L* histogram, exactly like the contest scorer.
    """
    L = lab_l_float(rgb)
    gray = L / 255.0
    return np.array(
        [
            float(gray.mean()),
            float(gray.std()),          # population SD
            entropy(np.clip(L + 0.5, 0, 255).astype(np.uint8)),
            average_gradient(gray),
        ],
        dtype=np.float64,
    )


def metrics_from_gray(gray: np.ndarray) -> np.ndarray:
    """Metrics from a float grayscale image in [0, 1] (quantised to 8 bit)."""
    u8 = np.clip(gray * 255.0 + 0.5, 0, 255).astype(np.uint8)
    g = u8.astype(np.float64) / 255.0
    return np.array(
        [float(g.mean()), float(g.std()), entropy(u8), average_gradient(g)],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# z-score
# ---------------------------------------------------------------------------
def z_scores(metrics: Iterable[float]) -> np.ndarray:
    m = np.asarray(metrics, dtype=np.float64)
    return (m - MU) / SIGMA


def zbar(metrics: Iterable[float]) -> float:
    return float(z_scores(metrics).mean())


def normalised_target_hinge(metrics: Iterable[float]) -> float:
    """Hinge loss in z units for every metric below its beat-all target."""
    m = np.asarray(metrics, dtype=np.float64)
    return float(np.maximum(0.0, (OPT_TARGETS - m) / SIGMA).sum())


# ---------------------------------------------------------------------------
# Bulk evaluation
# ---------------------------------------------------------------------------
def evaluate_folder(folder: str | Path, pattern: str = "*.png") -> dict:
    """Evaluate every image in a folder and return aggregate statistics."""
    files = sorted(Path(folder).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No images found in {folder}")
    per_image = np.stack([compute_metrics(load_rgb(f)) for f in files])
    mean = per_image.mean(axis=0)
    std = per_image.std(axis=0)
    result = {name: float(mean[i]) for i, name in enumerate(METRIC_NAMES)}
    result.update({f"{name}_std": float(std[i]) for i, name in enumerate(METRIC_NAMES)})
    result["zbar"] = zbar(mean)
    result["n"] = len(files)
    result["files"] = [str(f) for f in files]
    result["per_image"] = per_image
    return result


def format_row(name: str, metrics: Mapping[str, float]) -> str:
    return (
        f"{name:<22s} "
        f"MLI={metrics['MLI']:.4f}  CI={metrics['CI']:.4f}  "
        f"E={metrics['E']:.4f}  AG={metrics['AG']:.4f}  "
        f"zbar={metrics.get('zbar', zbar([metrics[k] for k in METRIC_NAMES])):+.4f}"
    )


if __name__ == "__main__":
    import sys

    for folder in sys.argv[1:]:
        res = evaluate_folder(folder)
        print(format_row(Path(folder).name, res))
