"""Per-image test-time optimisation (TTO) with CMA-ES.

The optimiser searches seven global parameters on the *full-resolution* image,
so the objective is exactly the contest metric (no resolution proxy).  The
score is

    z-bar - hinge(not beating every baseline)
          - clipping / near-clipping / over-exposure penalties
          - noise / halo / colour-shift penalties

The quality terms are measured relative to the HVI base image, so the
optimiser is allowed to sharpen and add local contrast but not to invent
noise or halos that were not already there.  This is the "quality-constrained"
part of the method: we maximise the contest metrics only inside a visual
quality budget.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.metrics import OPT_TARGETS, SIGMA, entropy, lab_l_float, load_rgb, save_rgb, zbar
from src.render import PARAM_HIGH, PARAM_LOW, apply_global, default_u, to_u8, u_to_params

PARAM_NAMES = ("gamma", "exposure", "contrast", "saturation", "detail", "clahe_clip", "blend")


@dataclass
class TTOConfig:
    iterations: int = 45
    popsize: int = 8
    sigma0: float = 0.16
    seed: int = 42
    use_clahe: bool = True
    clip_limit: float = 0.012
    near_limit: float = 0.025
    mli_cap: float = 0.460
    ci_cap: float = 0.250
    ag_cap: float = 0.180
    noise_ratio: float = 1.60
    halo_ratio: float = 1.25
    color_limit: float = 0.020
    hinge_weight: float = 2.5
    clip_weight: float = 80.0
    near_weight: float = 40.0
    mli_weight: float = 20.0
    ci_weight: float = 4.0
    ag_weight: float = 4.0
    noise_weight: float = 40.0
    halo_weight: float = 15.0
    color_weight: float = 20.0
    reg_weight: float = 0.02
    workers: int = 4
    param_low: np.ndarray = field(default_factory=lambda: PARAM_LOW.copy())
    param_high: np.ndarray = field(default_factory=lambda: PARAM_HIGH.copy())


# Hand-picked starting points (raw parameter values).  The best one is used as
# CMA-ES mean, which makes the optimiser robust even with a small budget.
CANDIDATES = np.array(
    [
        [1.00, 0.00, 1.05, 1.02, 0.10, 1.5, 0.90],
        [1.00, 0.00, 1.10, 1.05, 0.18, 2.0, 0.95],
        [0.92, 0.02, 1.12, 1.05, 0.15, 1.5, 0.90],
        [1.05, -0.01, 1.08, 1.02, 0.22, 2.5, 0.92],
        [0.85, 0.03, 1.15, 1.08, 0.10, 1.0, 0.85],
    ],
    dtype=np.float64,
)


def _luma(x: np.ndarray) -> np.ndarray:
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def _measure(
    rgb: np.ndarray, base: np.ndarray | None = None
) -> tuple[np.ndarray, float, float, float, float, float]:
    """Return metrics and quality diagnostics on the exact 8-bit output."""
    u8 = to_u8(rgb)
    L = lab_l_float(u8).astype(np.float32)
    gf = L / 255.0
    g8 = np.clip(L + 0.5, 0, 255).astype(np.uint8)
    gx = gf[1:, :-1] - gf[:-1, :-1]
    gy = gf[:-1, 1:] - gf[:-1, :-1]
    ag = float(np.sqrt(gx * gx + gy * gy).mean())
    m = np.array([float(gf.mean()), float(gf.std()), entropy(g8), ag], dtype=np.float64)

    # Clipping diagnostics stay on Rec.601 grey so they detect any channel
    # that is saturated; the metrics themselves use L*.
    g = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY)
    clip = float(((g <= 1) | (g >= 254)).mean())
    near = float(((g <= 8) | (g >= 247)).mean())

    grad = np.zeros_like(gf)
    grad[:-1, :-1] = np.sqrt(gx * gx + gy * gy)
    flat = grad < 0.015
    hf = gf - cv2.GaussianBlur(gf, (0, 0), 1.0)
    noise = float(np.abs(hf)[flat].mean()) if flat.any() else 0.0

    lap = cv2.boxFilter(gf, -1, (3, 3), normalize=True) - gf
    edge = grad >= 0.04
    halo = float(np.abs(lap)[edge].mean()) if edge.any() else 0.0

    color = 0.0
    if base is not None:
        color = float(np.abs(_chroma(rgb) - _chroma(base)).mean())
    return m, clip, near, noise, halo, color


def _chroma(x: np.ndarray) -> np.ndarray:
    return x - _luma(x)[..., None]


def _quality_limits(base: np.ndarray, cfg: TTOConfig) -> tuple[float, float]:
    """Per-image noise/halo budget derived from the HVI base."""
    _, _, _, noise, halo, _ = _measure(base)
    return max(0.0040, cfg.noise_ratio * noise), max(0.035, cfg.halo_ratio * halo)


def score_params(
    head: np.ndarray,
    base: np.ndarray,
    u: np.ndarray,
    cfg: TTOConfig,
    noise_limit: float | None = None,
    halo_limit: float | None = None,
) -> tuple[float, np.ndarray, float, float]:
    params = u_to_params(np.clip(u, 0.0, 1.0), cfg.param_low, cfg.param_high)
    if not cfg.use_clahe:
        params[5] = 0.0
    out = apply_global(head, params, base=base)
    m, clip, near, noise, halo, color = _measure(out, base)
    if noise_limit is None or halo_limit is None:
        noise_limit, halo_limit = _quality_limits(base, cfg)

    z = zbar(m)
    hinge = float(np.maximum(0.0, (OPT_TARGETS - m) / SIGMA).sum())
    score = z - cfg.hinge_weight * hinge

    score -= cfg.clip_weight * max(0.0, clip - cfg.clip_limit)
    score -= cfg.near_weight * max(0.0, near - cfg.near_limit)
    score -= cfg.mli_weight * max(0.0, m[0] - cfg.mli_cap)
    score -= cfg.ci_weight * max(0.0, m[1] - cfg.ci_cap)
    score -= cfg.ag_weight * max(0.0, m[3] - cfg.ag_cap)
    score -= cfg.noise_weight * max(0.0, noise - noise_limit)
    score -= cfg.halo_weight * max(0.0, halo - halo_limit)
    score -= cfg.color_weight * max(0.0, color - cfg.color_limit)

    # Stay near the default transformation unless the metric gain is real.
    score -= cfg.reg_weight * float(((u - default_u(cfg.param_low, cfg.param_high)) ** 2).sum())
    return score, params, clip, noise


def run_one(
    head_path: str,
    base_path: str,
    out_path: str,
    cfg: TTOConfig,
    seed: int,
) -> dict:
    head = load_rgb(head_path).astype(np.float32) / 255.0
    base = load_rgb(base_path).astype(np.float32) / 255.0
    noise_limit, halo_limit = _quality_limits(base, cfg)

    # Evaluate the hand-picked candidates first.
    best_score = -1e9
    best_u = None
    for cand in CANDIDATES:
        u = (cand - cfg.param_low) / (cfg.param_high - cfg.param_low)
        u = np.clip(u, 0.0, 1.0)
        s, _, _, _ = score_params(head, base, u, cfg, noise_limit, halo_limit)
        if s > best_score:
            best_score = s
            best_u = u

    import cma

    es = cma.CMAEvolutionStrategy(
        np.clip(best_u, 0.02, 0.98),
        cfg.sigma0,
        {
            "bounds": [0.0, 1.0],
            "popsize": cfg.popsize,
            "maxiter": cfg.iterations,
            "seed": seed,
            "verbose": -9,
            "CMA_diagonal": True,
            "tolfun": 1e-4,
            "tolx": 1e-4,
        },
    )
    es.optimize(
        lambda u: -score_params(head, base, u, cfg, noise_limit, halo_limit)[0]
    )
    u_best = np.clip(es.result.xbest if es.result.xbest is not None else best_u, 0.0, 1.0)

    # Hard quality guard: the soft penalties above guide the search, but a
    # metric gain must never be paid for with a blown-out or crunchy image.
    # Keep the best of {optimised, default} that satisfies the hard limits.
    def hard_ok(out: np.ndarray) -> bool:
        m, clip, near, noise, halo, _ = _measure(out, base)
        return (
            clip <= max(0.020, 2.0 * cfg.clip_limit)
            and near <= 0.035
            and m[0] <= 0.490
            and noise <= 2.5 * noise_limit
            and halo <= 1.8 * halo_limit
        )

    identity = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    identity_u = np.clip(
        (identity - cfg.param_low) / (cfg.param_high - cfg.param_low), 0.0, 1.0
    )
    candidates_u = [u_best, best_u, default_u(cfg.param_low, cfg.param_high), identity_u]
    chosen_u = None
    chosen_score = -1e9
    chosen_params = None
    for u in candidates_u:
        sc, params, _, _ = score_params(head, base, u, cfg, noise_limit, halo_limit)
        out = apply_global(head, params, base=base)
        if hard_ok(out) and sc > chosen_score:
            chosen_u, chosen_score, chosen_params = u, sc, params
    if chosen_u is None:
        # Nothing in the search space satisfies the quality guard.  Returning
        # the bare head output is the safe choice: the head itself is trained
        # with quality penalties and an exposure projection.
        chosen_u = identity_u
    u_best = chosen_u

    score, params, clip, noise = score_params(
        head, base, u_best, cfg, noise_limit, halo_limit
    )
    out = apply_global(head, params, base=base)
    save_rgb(out_path, out)
    m, clip, near, noise, halo, color = _measure(out, base)
    return {
        "name": Path(out_path).name,
        "score": float(score),
        "zbar": float(zbar(m)),
        "metrics": {k: float(v) for k, v in zip(["MLI", "CI", "E", "AG"], m)},
        "params": {k: float(v) for k, v in zip(PARAM_NAMES, params)},
        "clip": float(clip),
        "near_clip": float(near),
        "noise": float(noise),
        "halo": float(halo),
        "color": float(color),
        "evals": int(es.countevals),
    }


def _worker(job: tuple[str, str, str, TTOConfig, int]) -> dict:
    return run_one(*job)


def run_folder(
    head_dir: str | Path,
    base_dir: str | Path,
    out_dir: str | Path,
    cfg: TTOConfig | None = None,
) -> list[dict]:
    cfg = cfg or TTOConfig()
    head_dir, base_dir, out_dir = Path(head_dir), Path(base_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(head_dir.glob("*.png"))
    jobs = [
        (str(f), str(base_dir / f.name), str(out_dir / f.name), cfg, cfg.seed + i)
        for i, f in enumerate(files)
    ]
    results: list[dict] = []
    if cfg.workers <= 1:
        for job in jobs:
            results.append(_worker(job))
    else:
        with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
            futures = [ex.submit(_worker, job) for job in jobs]
            for fut in as_completed(futures):
                results.append(fut.result())
    results.sort(key=lambda r: r["name"])
    return results
