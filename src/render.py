"""NumPy/OpenCV rendering pipeline used by test-time optimisation and inference.

The seven global parameters are deliberately the same kind of operations the
refinement head learns internally, so TTO is a calibration layer rather than a
different algorithm:

    gamma, exposure, contrast, saturation, detail, CLAHE clip, blend-with-base

All operations act on float RGB [0,1].  CLAHE and the unsharp mask act on luma
only, preserving hue and avoiding colour fringes.
"""

from __future__ import annotations

import cv2
import numpy as np

PARAM_NAMES = (
    "gamma",
    "exposure",
    "contrast",
    "saturation",
    "detail",
    "clahe_clip",
    "blend",
)

PARAM_LOW = np.array([0.65, -0.06, 0.85, 0.85, 0.00, 0.0, 0.30], dtype=np.float64)
PARAM_HIGH = np.array([1.40, 0.08, 1.40, 1.25, 0.70, 4.5, 1.00], dtype=np.float64)
PARAM_DEFAULT = np.array([1.00, 0.00, 1.05, 1.02, 0.10, 1.5, 0.90], dtype=np.float64)

# Search profiles.  "safe" is the default submission setting; "balanced" is a
# slightly wider search used for the ablation table; "max" is the aggressive
# metric-chasing setting that shows what the metrics alone would do.
PROFILES = {
    "safe": {
        "low": np.array([0.85, -0.04, 0.92, 0.92, 0.00, 0.0, 0.40]),
        "high": np.array([1.55, 0.04, 1.16, 1.10, 0.25, 1.5, 0.95]),
    },
    "balanced": {
        "low": np.array([0.80, -0.05, 0.90, 0.90, 0.00, 0.0, 0.30]),
        "high": np.array([1.55, 0.05, 1.22, 1.15, 0.35, 2.2, 1.00]),
    },
    "final": {
        "low": np.array([0.80, -0.05, 0.90, 0.90, 0.00, 0.0, 0.40]),
        "high": np.array([1.55, 0.05, 1.25, 1.15, 0.50, 3.0, 1.00]),
    },
    "max": {
        "low": np.array([0.65, -0.06, 0.85, 0.85, 0.00, 0.0, 0.30]),
        "high": np.array([1.55, 0.08, 1.35, 1.25, 0.70, 4.5, 1.00]),
    },
}


def luma(x: np.ndarray) -> np.ndarray:
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def mean_contrast(img: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Mean-preserving contrast: keeps the image mean, widens L* spread.

    ``amount`` > 1 raises the CI (contrast index = std of L*) without shifting
    exposure.  Used as a post-head knob for the Retinex branch, whose gamma
    prior is intentionally flat and therefore low-contrast.
    """
    if abs(amount - 1.0) < 1e-4:
        return img
    mu = img.mean(axis=(0, 1), keepdims=True)
    return np.clip(mu + amount * (img - mu), 0.0, 1.0)


def denoise_nlm(img: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Non-local-means denoise, much stronger than a small bilateral filter.

    The Retinex base lifts dark pixels with a gamma prior, which multiplies
    sensor grain by 2-3x.  Bilateral filtering only shaves a little of it, so
    the branch needs NLM before the contrast/CLAHE post-render.  ``strength``
    is the OpenCV ``h`` value in 8-bit units (0 disables).
    """
    if strength <= 1e-4:
        return img
    u8 = (img * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
    out = cv2.fastNlMeansDenoisingColored(u8, None, float(strength), float(strength), 7, 21)
    return out.astype(np.float32) / 255.0


def denoise(img: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Edge-preserving bilateral denoise for the Retinex post-render.

    CLAHE / strong contrast amplify sensor grain on dark images; ``strength``
    is the bilateral sigmaColor in [0, 1] units.  0 disables it.
    """
    if strength <= 1e-4:
        return img
    out = cv2.bilateralFilter(
        img.astype(np.float32), d=5, sigmaColor=float(strength), sigmaSpace=5
    )
    return np.clip(out, 0.0, 1.0)


def to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def apply_global(
    img: np.ndarray,
    params: np.ndarray,
    base: np.ndarray | None = None,
    clahe_tile: int = 16,
) -> np.ndarray:
    """Apply the seven global parameters to a float RGB image."""
    gamma, exposure, contrast, saturation, detail, clahe_clip, blend = params
    x = np.clip(img + exposure, 0.0, 1.0) ** gamma
    x = np.clip((x - 0.5) * contrast + 0.5, 0.0, 1.0)

    if clahe_clip > 0.05:
        y = luma(x)
        clahe = cv2.createCLAHE(
            clipLimit=float(clahe_clip), tileGridSize=(clahe_tile, clahe_tile)
        )
        y2 = clahe.apply(to_u8(y)).astype(np.float32) / 255.0
        x = np.clip(x + (y2 - y)[..., None], 0.0, 1.0)

    if abs(saturation - 1.0) > 1e-4:
        y = luma(x)[..., None]
        x = np.clip(y + saturation * (x - y), 0.0, 1.0)

    if detail > 1e-4:
        y = luma(x)
        yb = cv2.GaussianBlur(y, (0, 0), 1.0)
        y2 = np.clip(y + detail * (y - yb), 0.0, 1.0)
        x = np.clip(x + (y2 - y)[..., None], 0.0, 1.0)

    if base is not None and blend < 0.999:
        x = np.clip(blend * x + (1.0 - blend) * base, 0.0, 1.0)
    return x


def u_to_params(
    u: np.ndarray,
    low: np.ndarray = PARAM_LOW,
    high: np.ndarray = PARAM_HIGH,
) -> np.ndarray:
    return low + np.asarray(u) * (high - low)


def params_to_u(
    p: np.ndarray,
    low: np.ndarray = PARAM_LOW,
    high: np.ndarray = PARAM_HIGH,
) -> np.ndarray:
    return (np.asarray(p) - low) / (high - low)


def default_u(low: np.ndarray = PARAM_LOW, high: np.ndarray = PARAM_HIGH) -> np.ndarray:
    return np.clip(params_to_u(PARAM_DEFAULT, low, high), 0.02, 0.98)
