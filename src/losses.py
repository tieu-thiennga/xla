"""Losses used to train the refinement head.

The metric part is a differentiable approximation of the contest metrics:
MLI and CI are exact, AG is exact, entropy uses a soft 64-bin histogram.
The quality part discourages clipping, flat-region noise, colour drift and
ringing, so metric optimisation does not destroy the picture.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MU = torch.tensor([0.25346, 0.14870, 6.67920, 0.05878])
SIGMA = torch.tensor([0.04648, 0.04552, 0.33039, 0.03247])
TARGETS = torch.tensor([0.3357, 0.2125, 7.2384, 0.1092])
# Upper edge of the acceptable metric band.  Without it the optimiser keeps
# buying z-score with exposure until highlights are gone.  These caps sit just
# above the AWF row: high enough to beat every baseline, low enough that the
# head cannot buy AG with noise or MLI with clipped white walls.
BAND_HIGH = torch.tensor([0.4400, 0.2250, 7.4500, 0.1150])


def luma(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def lab_l_torch(x: torch.Tensor) -> torch.Tensor:
    """Differentiable CIELAB L* in [0, 1] (standard sRGB, D65)."""
    x = x.clamp(0.0, 1.0)
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    y = 0.2126729 * lin[:, 0:1] + 0.7151522 * lin[:, 1:2] + 0.0721750 * lin[:, 2:3]
    f = torch.where(
        y > 0.008856,
        torch.pow(y.clamp_min(1e-12), 1.0 / 3.0),
        7.787 * y + 16.0 / 116.0,
    )
    return (116.0 * f - 16.0) / 100.0


def soft_entropy(gray: torch.Tensor, bins: int = 256, sigma: float = 0.006, samples: int = 4096) -> torch.Tensor:
    """Differentiable Shannon entropy (base 2) of a soft histogram."""
    b, h, w = gray.shape
    x = gray.flatten(1)
    n = x.shape[1]
    if n > samples:
        step = max(1, n // samples)
        x = x[:, ::step][:, :samples]
    centers = torch.linspace(0.5 / bins, 1.0 - 0.5 / bins, bins, device=x.device, dtype=x.dtype)
    d = (x.unsqueeze(-1) - centers) ** 2
    weights = torch.exp(-d / (2.0 * sigma * sigma))
    p = weights.mean(dim=1)
    p = p / (p.sum(dim=1, keepdim=True) + 1e-8)
    return -(p * torch.log(p + 1e-8)).sum(dim=1) / math.log(2.0)


def metric_vector(out: torch.Tensor) -> torch.Tensor:
    """Return (B,4) = [MLI, CI, E, AG] on the CIELAB L* channel."""
    g = lab_l_torch(out).squeeze(1)
    mli = g.mean(dim=(1, 2))
    ci = g.std(dim=(1, 2), unbiased=False)
    ent = soft_entropy(g)
    # Calibration to the exact 256-bin entropy of the 8-bit L* histogram
    # (fit on LOL-v2-real; RMSE 0.051 bit).
    ent = 1.0539 * ent - 0.3451
    gx = g[:, 1:, :-1] - g[:, :-1, :-1]
    gy = g[:, :-1, 1:] - g[:, :-1, :-1]
    ag = torch.sqrt(gx * gx + gy * gy + 1e-12).mean(dim=(1, 2))
    return torch.stack([mli, ci, ent, ag], dim=1)


def metric_loss(
    out: torch.Tensor,
    hinge_weight: float = 1.5,
    band_weight: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Negative mean z-score plus a hinge for not beating every baseline.

    The band term penalises metrics above the usable range, which is what
    stops the head from turning every wall into a white blob.
    """
    m = metric_vector(out)
    mu = MU.to(out.device, out.dtype)
    sig = SIGMA.to(out.device, out.dtype)
    tgt = TARGETS.to(out.device, out.dtype)
    band = BAND_HIGH.to(out.device, out.dtype)
    z = ((m - mu) / sig).mean(dim=1)
    hinge = torch.relu((tgt - m) / sig).sum(dim=1)
    over = torch.relu((m - band) / sig).sum(dim=1)
    loss = -z.mean() + hinge_weight * hinge.mean() + band_weight * over.mean()
    return loss, m.detach()


def quality_penalty(out: torch.Tensor, base: torch.Tensor, gt: torch.Tensor | None = None) -> torch.Tensor:
    y = luma(out)
    # Penalise both hard clipping and the near-white/near-black regions that
    # are already unrecoverable after 8-bit quantisation.
    clip = (F.relu(out - 0.97) ** 2).mean() + (F.relu(0.03 - out) ** 2).mean()
    over = (y > 0.95).to(y.dtype).mean()
    under = (y < 0.02).to(y.dtype).mean()
    near_high = (y > 0.90).to(y.dtype).mean()

    hf = y - F.avg_pool2d(y, 3, 1, 1)
    gx = y[:, :, 1:, :-1] - y[:, :, :-1, :-1]
    gy = y[:, :, :-1, 1:] - y[:, :, :-1, :-1]
    grad = torch.sqrt(gx * gx + gy * gy + 1e-12)
    flat = (grad < 0.015).to(y.dtype)
    noise = (hf[:, :, :-1, :-1].abs() * flat).sum() / (flat.sum() + 1.0)

    chroma_out = out - y
    chroma_base = base - luma(base)
    color = (chroma_out - chroma_base).abs().mean()

    # Natural-brightness term.  The metric reward likes a bright image, so
    # without this the head pushes every dark scene towards MLI ~0.45 even when
    # the HVI base was correctly exposed.  Allow a small (+0.03) lift, then
    # penalise further brightening strongly; darkening is allowed more room.
    l_out = lab_l_torch(out)
    l_base = lab_l_torch(base)
    mli_out = l_out.mean(dim=(1, 2, 3))
    mli_base = l_base.mean(dim=(1, 2, 3))
    bright = (F.relu(mli_out - mli_base - 0.05) ** 2).mean()
    dark = (F.relu(mli_base - mli_out - 0.05) ** 2).mean()

    # Halo/ringing: overshoot next to strong edges is the most visible failure
    # mode of local-contrast enhancement, so weight it by an edge mask.
    lap = F.avg_pool2d(y, 3, 1, 1) - y
    edge = (grad > 0.04).to(y.dtype)
    halo = (
        (F.relu(-lap[:, :, :-1, :-1]) ** 2 + 0.3 * F.relu(lap[:, :, :-1, :-1]) ** 2) * edge
    ).sum() / (edge.sum() + 1.0)

    # Texture overshoot: allow deliberate crispness (up to ~2.2x the GT
    # high-frequency energy, about the AWF benchmark level) but stop grass and
    # foliage from turning into static.
    over_detail = out.new_zeros(())
    if gt is not None:
        y_gt = luma(gt)
        hf_gt = y_gt - F.avg_pool2d(y_gt, 3, 1, 1)
        over_detail = (F.relu(hf.abs() - 2.2 * hf_gt.abs() - 0.020) ** 2).mean()

    return (
        60.0 * clip
        + 10.0 * over
        + 3.0 * under
        + 1.5 * near_high
        + 2.0 * noise
        + 1.0 * color
        + 250.0 * bright
        + 100.0 * dark
        + 120.0 * halo
        + 80.0 * over_detail
    )


def flat_noise_loss(out: torch.Tensor, gt: torch.Tensor, thr: float = 0.015) -> torch.Tensor:
    """Penalise high-frequency energy where the GT is flat.

    Gamma-lifting a dark image multiplies sensor grain, and L1 reconstruction
    alone does not remove it: the network can reproduce the grain cheaply and
    still lower L1 slightly.  This term is the differentiable counterpart of
    the ``noise`` diagnostic used by the tuner/guard (mean |HF| on flat
    pixels), so training directly optimises the quantity the quality budget
    measures.
    """
    y = luma(out)
    y_gt = luma(gt)
    hf = y - F.avg_pool2d(y, 3, 1, 1)
    dx = y_gt[:, :, 1:, :-1] - y_gt[:, :, :-1, :-1]
    dy = y_gt[:, :, :-1, 1:] - y_gt[:, :, :-1, :-1]
    grad = torch.sqrt(dx * dx + dy * dy + 1e-12)
    flat = (grad < thr).to(y.dtype)
    return (hf[:, :, :-1, :-1].abs() * flat).sum() / (flat.sum() + 1.0)


def detail_loss(out: torch.Tensor, gt: torch.Tensor, gain: float = 1.5) -> torch.Tensor:
    """Match (and slightly exaggerate) the GT high-frequency layer.

    HVI output is smooth; this term teaches the head to recover real texture
    from the low-light input instead of amplifying sensor noise.  The loss is
    computed on luma only, so the detail branch cannot create colour fringes.
    """
    y_out = luma(out)
    y_gt = luma(gt)
    hf_out = y_out - F.avg_pool2d(y_out, 3, 1, 1)
    hf_gt = y_gt - F.avg_pool2d(y_gt, 3, 1, 1)
    return F.l1_loss(hf_out, gain * hf_gt)


def gradient_loss(out: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """L1 on horizontal/vertical luma gradients (edge/structure loss)."""
    y_out, y_gt = luma(out), luma(gt)
    dx_out = y_out[:, :, :, 1:] - y_out[:, :, :, :-1]
    dx_gt = y_gt[:, :, :, 1:] - y_gt[:, :, :, :-1]
    dy_out = y_out[:, :, 1:, :] - y_out[:, :, :-1, :]
    dy_gt = y_gt[:, :, 1:, :] - y_gt[:, :, :-1, :]
    return F.l1_loss(dx_out, dx_gt) + F.l1_loss(dy_out, dy_gt)


class SSIMLoss(nn.Module):
    """Differentiable 1-SSIM with a uniform 11x11 window (MPS friendly)."""

    def __init__(self, window: int = 11) -> None:
        super().__init__()
        self.window = window

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pad = self.window // 2
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        mu_x = F.avg_pool2d(x, self.window, 1, pad)
        mu_y = F.avg_pool2d(y, self.window, 1, pad)
        sigma_x = F.avg_pool2d(x * x, self.window, 1, pad) - mu_x * mu_x
        sigma_y = F.avg_pool2d(y * y, self.window, 1, pad) - mu_y * mu_y
        sigma_xy = F.avg_pool2d(x * y, self.window, 1, pad) - mu_x * mu_y
        ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
            (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
        )
        return 1.0 - ssim.mean()
