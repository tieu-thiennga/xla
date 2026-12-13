"""Retinex-inspired from-scratch low-light enhancer (no transformer).

The branch keeps a *fixed smooth Retinex illumination prior* but removes the
noise-amplifying ``R * L`` output path:

    L0    = smooth(max_channel(I), 15)
    R0    = I / (L0 + eps)                     # reflectance prior
    prior = I ** gamma                         # gamma-lift, keeps colour ratios
    delta = out_scale * tanh(UNet([I, prior, smooth(R0), L0]))
    base  = clamp(prior + delta, 0, 1)

Why not ``base = R * L``?
    On LOL-v2-real the low image is very dark (mean ~0.1).  Dividing by the
    small illumination maps sensor noise up by 3-5x; measured base AG was
    3-5x above GT and PSNR only ~14 dB, because the network faithfully
    reproduced amplified noise as fake texture.  The additive formulation here
    never divides in the output path: ``prior`` is a plain gamma-lift and the
    U-Net learns a full-image residual, so it can fix colour, exposure and
    detail without being forced to amplify the noisy reflectance layer.

``gamma`` is a single learnable scalar shared by all channels.  A per-channel
exponent can "win" MLI by brightening green more than red/blue, which produces
the strong green cast seen on grass/carpet scenes; the scalar exponent keeps
the input colour ratios intact.

The output is a 3-channel RGB base in [0, 1], so the existing
``RefinementHead`` + ``quality_guard`` pipeline is reused unchanged.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.scratch import ConvBlock


def _pad_to_multiple(x: torch.Tensor, multiple: int = 8) -> tuple[torch.Tensor, int, int]:
    h, w = x.shape[-2:]
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


def _smooth(x: torch.Tensor, kernel: int) -> torch.Tensor:
    """Replicate-padded box blur, safe for small crops."""
    if kernel <= 1:
        return x
    pad = kernel // 2
    x = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    return F.avg_pool2d(x, kernel, 1, 0)


def _highlight_rolloff(x: torch.Tensor, knee: float = 0.88, span: float = 0.12) -> torch.Tensor:
    over = torch.relu(x - knee)
    return torch.where(x > knee, knee + span * torch.tanh(over / span), x)


class RetinexUNet(nn.Module):
    """U-Net that predicts a full-image residual on an illumination prior.

    ``width=32`` gives ~4.6M parameters.  The network never multiplies a noisy
    reflectance by an illumination map; it adds a bounded residual to a smooth
    gamma-lifted image, which keeps initialisation stable and avoids the
    from-scratch failure modes (flat mean output, amplified sensor noise).
    """

    def __init__(
        self,
        width: int = 32,
        gamma0: float = 0.45,
        out_scale: float = 0.40,
        illum_kernel: int = 15,
        feature_smooth: int = 3,
    ) -> None:
        super().__init__()
        w = width
        self.out_scale = float(out_scale)
        self.illum_kernel = int(illum_kernel)
        self.feature_smooth = int(feature_smooth)

        # One shared learnable exponent.  Per-channel gamma shifts colour
        # ratios and is the main source of green/blue casts on this dataset.
        self.gamma0 = nn.Parameter(torch.tensor(float(gamma0)))

        # Input: low RGB (3) + prior (3) + smoothed reflectance (3) + L0 (1).
        self.enc1 = ConvBlock(10, w)
        self.enc2 = ConvBlock(w, 2 * w, stride=2)
        self.enc3 = ConvBlock(2 * w, 4 * w, stride=2)
        self.enc4 = ConvBlock(4 * w, 8 * w, stride=2)
        self.bottleneck = nn.Sequential(
            ConvBlock(8 * w, 8 * w),
            ConvBlock(8 * w, 8 * w),
        )
        self.dec4 = ConvBlock(8 * w + 8 * w, 4 * w)
        self.dec3 = ConvBlock(4 * w + 4 * w, 2 * w)
        self.dec2 = ConvBlock(2 * w + 2 * w, w)
        self.dec1 = ConvBlock(w + w, w)

        self.out_head = nn.Conv2d(w, 3, 1)

        # Identity residual at init: base == prior, so training starts from a
        # clean gamma-lifted image instead of random noise.
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ):
        """x: (B, 3, H, W) RGB in [0, 1]. Returns base RGB, or (base, aux)."""
        # Fixed smooth illumination prior.  max-channel is the standard
        # Retinex choice; we only use it as a *feature*, never as a divisor in
        # the output path.
        l0 = x.max(dim=1, keepdim=True).values
        l0 = _smooth(l0, self.illum_kernel).clamp_min(1e-3)
        r0 = (x / l0).clamp(0.0, 2.0)
        r0_feat = _smooth(r0, self.feature_smooth)

        gamma = self.gamma0.clamp(0.35, 0.60)
        prior = x.clamp_min(1e-4).pow(gamma)

        feat_in = torch.cat([x, prior, r0_feat, l0], dim=1)
        e1 = self.enc1(feat_in)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bottleneck(e4)

        d4 = self.dec4(
            torch.cat([F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False), e4], 1)
        )
        d3 = self.dec3(
            torch.cat([F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], 1)
        )
        d2 = self.dec2(
            torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], 1)
        )
        d1 = self.dec1(
            torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], 1)
        )

        delta = self.out_scale * torch.tanh(self.out_head(d1))
        out = (prior + delta).clamp(0.0, 1.0)
        out = _highlight_rolloff(out)

        if return_aux:
            return out, {"delta": delta, "prior": prior, "gamma": gamma, "illum": l0}
        return out


class RetinexEnhancer:
    """Inference wrapper with the same interface as ``HVIEnhancer``."""

    def __init__(
        self,
        weights: str | Path,
        device: str | torch.device = "cpu",
        width: int = 32,
        gamma0: float = 0.45,
        out_scale: float = 0.40,
    ) -> None:
        self.device = torch.device(device)
        ckpt = torch.load(str(weights), map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        illum_kernel, feature_smooth = 15, 3
        if isinstance(ckpt, dict):
            width = int(ckpt.get("width", width))
            gamma0 = float(ckpt.get("gamma0", gamma0))
            out_scale = float(ckpt.get("out_scale", out_scale))
            illum_kernel = int(ckpt.get("illum_kernel", illum_kernel))
            feature_smooth = int(ckpt.get("feature_smooth", feature_smooth))
        # Backward compatibility with older checkpoints (per-channel or (1,1,1,1)).
        if "gamma0" in state:
            if state["gamma0"].numel() == 3:
                state["gamma0"] = state["gamma0"].mean().reshape(())
            elif state["gamma0"].numel() == 1:
                state["gamma0"] = state["gamma0"].reshape(())
        self.model = RetinexUNet(
            width=width,
            gamma0=gamma0,
            out_scale=out_scale,
            illum_kernel=illum_kernel,
            feature_smooth=feature_smooth,
        )
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device, dtype=torch.float32)
        xp, h, w = _pad_to_multiple(x, 8)
        y = self.model(xp)[..., :h, :w]
        return y.clamp(0.0, 1.0)
