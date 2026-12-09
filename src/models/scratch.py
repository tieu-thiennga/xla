"""From-scratch low-light enhancer (no external pretrained weights).

This is the "no pretrained backbone" branch of the project.  It is a compact
U-Net that predicts a per-pixel exposure curve around a learnable global gamma:

    gamma = gamma0(per-channel) + local_scale * tanh(delta)
    out   = clamp(low ** gamma, 0, 1)

The global gamma does the heavy exposure lift (stable to optimise); the U-Net
only learns a bounded local residual, so it cannot run away and saturate the
way a free per-pixel gamma map does.  There is no BatchNorm (which tends to
wash out colour on LOL-v2) and the model is small enough to train on an M1 Pro
in well under an hour.

It is used exactly like :class:`src.models.hvi.HVIEnhancer`: its outputs are
cached once, and the same refinement head / quality guard run on top.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pad_to_multiple(x: torch.Tensor, multiple: int = 8) -> tuple[torch.Tensor, int, int]:
    h, w = x.shape[-2:]
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, stride=1, padding=1),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ScratchUNet(nn.Module):
    """4-level U-Net that predicts a per-pixel exposure curve.

    ``width=32`` gives ~4.5M parameters.  ``output_mode='gamma'`` (default)
    applies a per-channel gamma map, which brightens shadows *and* amplifies
    their detail (a purely additive residual does not).  ``'residual'`` is kept
    for ablation.
    """

    def __init__(
        self,
        width: int = 32,
        shift: float = 0.8,
        output_mode: str = "gamma_res",
        gamma0: float = 0.35,
        local_scale: float = 0.20,
    ) -> None:
        super().__init__()
        w = width
        self.shift = shift
        self.output_mode = output_mode
        self.local_scale = local_scale
        # Learnable global gamma curve (one value per channel).  The heavy
        # exposure lift is done here, which is stable; the U-Net only learns a
        # bounded per-pixel residual on top, so it cannot saturate.
        self.gamma0 = nn.Parameter(torch.full((1, 3, 1, 1), float(gamma0)))
        self.enc1 = ConvBlock(3, w)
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
        self.out = nn.Conv2d(w, 3, 1)
        # The output conv must keep a normal-scale weight.  With tiny weights
        # (e.g. std=0.01) the gradient flowing back into the decoder is scaled
        # by those weights and the whole U-Net stalls, learning only the bias
        # and producing a constant image.  The identity mapping is instead set
        # through the bias below, so weight init can stay standard.
        with torch.no_grad():
            if output_mode == "gamma":
                # gamma = 0.30 + 1.70 * sigmoid(bias) = 1.0 at init.
                self.out.bias.fill_(-0.356)
            elif output_mode == "direct":
                # Start near a plausible mid-dark exposure instead of 0.5,
                # which avoids the "predict the dataset mean" local minimum.
                self.out.bias.fill_(-1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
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

        raw = self.out(d1)
        if self.output_mode == "residual":
            # Additive residual: strong gradients in dark regions, identity at
            # init.  ``shift`` is the maximum absolute lift/drop.
            out = x + self.shift * torch.tanh(raw)
        elif self.output_mode == "direct":
            out = torch.sigmoid(raw)
        elif self.output_mode == "gamma":
            # Per-channel gamma curve, identity at gamma=1.
            gamma = 0.30 + 1.70 * torch.sigmoid(raw)
            out = x.clamp_min(1e-4) ** gamma
        else:  # "gamma_res": global learnable gamma + bounded local residual
            gamma = self.gamma0 + self.local_scale * torch.tanh(raw)
            out = x.clamp_min(1e-4) ** gamma
        return out.clamp(0.0, 1.0)


class ScratchEnhancer:
    """Inference wrapper with the same interface as ``HVIEnhancer``."""

    def __init__(
        self,
        weights: str | Path,
        device: str | torch.device = "cpu",
        width: int = 32,
    ) -> None:
        self.device = torch.device(device)
        ckpt = torch.load(str(weights), map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        width = int(ckpt.get("width", width)) if isinstance(ckpt, dict) else width
        output_mode = ckpt.get("output_mode", "gamma_res") if isinstance(ckpt, dict) else "gamma_res"
        local_scale = float(ckpt.get("local_scale", 0.20)) if isinstance(ckpt, dict) else 0.20
        self.model = ScratchUNet(width=width, output_mode=output_mode, local_scale=local_scale)
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device, dtype=torch.float32)
        xp, h, w = _pad_to_multiple(x, 16)
        y = self.model(xp)[..., :h, :w]
        return y.clamp(0.0, 1.0)
