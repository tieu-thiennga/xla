"""Differentiable refinement head: learns a metric-aware residual on top of HVI.

Architecture
------------
A small U-Net (3 down / 3 up, width 32) takes

    [ HVI base (3ch), low input (3ch), low luma (1ch) ]  -> 7 channels

and predicts

    * a colour residual            (3ch, bounded +-0.06)
    * a fine detail map            (1ch, 0..4.5)
    * a local-contrast gain map    (1ch, 0.5..1.3)
    * a low-light detail-transfer  (1ch, 0..3.4) from a soft-shrunk input band-pass
    * five global tone parameters  (gamma, exposure, contrast, saturation, blend)

The two spatial maps act on luma only, which sharpens / adds local contrast
without introducing colour fringes.  HVI output is smooth, so the head cannot
create detail by sharpening it; the transfer map injects the mid/high-frequency
layer of the low-light input, gated per pixel by the network.  Before the
detail/gain maps amplify a high-frequency residual we soft-shrink it by a small
noise floor (``sharpen_floor``), then soft-clip the residual with a tanh
(``detail_sat``) so extreme edges do not ring, while moderate texture is still
amplified linearly.  The transfer itself is soft-thresholded for the same
reason.
The global tone parameters have a deliberately narrow range and an exposure
safety layer that follows the HVI base brightness: the head must not "win" the
metrics by washing dark scenes out.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def luma(x: torch.Tensor) -> torch.Tensor:
    """Rec.601 luma for RGB in [0,1], shape (B,1,H,W)."""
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


def highlight_rolloff(x: torch.Tensor, knee: float = 0.88, span: float = 0.12) -> torch.Tensor:
    """Smooth highlight compression instead of hard clipping.

    Values above ``knee`` are mapped with a tanh curve that asymptotes to
    ``knee + span`` (< 1).  This keeps specular highlights and bright walls
    from turning into flat white blobs when the head sharpens them, while
    remaining differentiable and monotonic.
    """
    over = torch.relu(x - knee)
    return torch.where(x > knee, knee + span * torch.tanh(over / span), x)


def median3(x: torch.Tensor) -> torch.Tensor:
    """3x3 median filter (differentiable; removes salt-and-pepper sensor noise)."""
    b, _, h, w = x.shape
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    patches = F.unfold(padded, 3).view(b, 9, h * w)
    return patches.median(dim=1).values.view(b, 1, h, w)


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.act(self.conv1(x))))


class RefinementHead(nn.Module):
    def __init__(
        self,
        width: int = 32,
        detail_max: float = 4.5,
        gain_max: float = 1.3,
        transfer_max: float = 3.4,
        project: bool = True,
        straight_through: bool = False,
        transfer_mode: str = "shrink",
        shrink_tau: float = 0.02,
        sharpen_floor: float = 0.005,
        detail_kernel: int = 3,
        detail_sat: float = 0.12,
    ) -> None:
        super().__init__()
        w = width
        self.detail_max = detail_max
        self.gain_max = gain_max
        self.transfer_max = transfer_max
        self.project = project
        self.straight_through = straight_through
        self.transfer_mode = transfer_mode
        self.shrink_tau = shrink_tau
        self.detail_kernel = detail_kernel
        self.detail_sat = detail_sat
        # Soft-shrink before amplifying the high-frequency residuals: a
        # difference smaller than the sensor noise floor is set to zero, so the
        # detail/gain maps cannot turn flat-area noise into fake texture.
        self.sharpen_floor = sharpen_floor
        self.enc1 = ConvBlock(7, w)
        self.enc2 = ConvBlock(w, 2 * w, stride=2)
        self.enc3 = ConvBlock(2 * w, 4 * w, stride=2)
        self.enc4 = ConvBlock(4 * w, 4 * w, stride=2)
        self.bottleneck = nn.Sequential(
            ConvBlock(4 * w, 4 * w),
            ConvBlock(4 * w, 4 * w),
        )
        self.dec3 = ConvBlock(4 * w + 4 * w, 2 * w)
        self.dec2 = ConvBlock(2 * w + 2 * w, w)
        self.dec1 = ConvBlock(w + w, w)
        self.map_head = nn.Conv2d(w, 6, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.theta_head = nn.Sequential(
            nn.Linear(4 * w, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 5),
        )

        # Start close to the identity transformation.
        nn.init.zeros_(self.map_head.weight)
        nn.init.zeros_(self.map_head.bias)
        with torch.no_grad():
            # detail sigmoid(-2.2) * 4.5 ~= 0.45, gain ~= 0.96 (near identity),
            # transfer sigmoid(-1.0) * 3.4 ~= 0.9 (active from the start).
            self.map_head.bias[3] = -2.2
            self.map_head.bias[4] = 0.3
            self.map_head.bias[5] = -1.0
            self.theta_head[-1].weight.mul_(0.1)
            # gamma=1.00, exposure=0, contrast=1.00, saturation=1.00, blend=0.95
            self.theta_head[-1].bias.copy_(
                torch.tensor([-0.288, 0.0, -1.609, -0.405, 2.2])
            )

    def forward(self, base: torch.Tensor, low: torch.Tensor):
        x = torch.cat([base, low, luma(low)], dim=1)

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bottleneck(e4)

        d3 = self.dec3(
            torch.cat([F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], 1)
        )
        d2 = self.dec2(
            torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], 1)
        )
        d1 = self.dec1(
            torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], 1)
        )

        maps = self.map_head(d1)
        res = 0.06 * torch.tanh(maps[:, 0:3])
        detail = self.detail_max * torch.sigmoid(maps[:, 3:4])
        gain = 0.5 + (self.gain_max - 0.5) * torch.sigmoid(maps[:, 4:5])
        transfer = self.transfer_max * torch.sigmoid(maps[:, 5:6])

        theta = self.theta_head(self.pool(b).flatten(1))
        out = tone_forward(base, theta)

        y = luma(out)
        def _shrink(d: torch.Tensor) -> torch.Tensor:
            if self.sharpen_floor <= 0:
                return d
            return torch.sign(d) * torch.relu(d.abs() - self.sharpen_floor)

        k = self.detail_kernel
        d = _shrink(y - F.avg_pool2d(y, k, 1, k // 2))
        if self.detail_sat > 0:
            s = self.detail_sat
            d = s * torch.tanh(d / s)
        y = y + detail * d
        m = F.avg_pool2d(y, 15, 1, 7)
        y = m + gain * _shrink(y - m)
        out = out + (y - luma(out)) + res

        # Detail transfer: HVI is smooth, so sharpening it cannot create
        # texture.  Inject a high-frequency layer of the low-light input, with
        # a learned per-pixel gain.  The mode controls how much sensor noise is
        # removed first:
        #   band5 : median 3x3 + 5x5 band-pass (cleanest, least AG)
        #   hp3   : median 3x3 + 3x3 high-pass (middle ground)
        #   raw   : 3x3 high-pass of the raw low image (old behaviour, noisiest)
        low_y = luma(low)
        if self.transfer_mode == "raw":
            low_hf = low_y - F.avg_pool2d(low_y, 3, 1, 1)
        elif self.transfer_mode == "hp3":
            low_s = median3(low_y)
            low_hf = low_s - F.avg_pool2d(low_s, 3, 1, 1)
        elif self.transfer_mode == "shrink":
            # Soft-threshold the raw 3x3 high-pass: low-amplitude sensor noise
            # is shrunk to zero, strong edges survive with a small bias.
            low_hf = low_y - F.avg_pool2d(low_y, 3, 1, 1)
            low_hf = torch.sign(low_hf) * torch.relu(low_hf.abs() - self.shrink_tau)
        else:
            low_s = median3(low_y)
            low_hf = low_s - F.avg_pool2d(low_s, 5, 1, 2)
        out = out + transfer * low_hf
        out = highlight_rolloff(out.clamp(0.0, 1.0))

        # Exposure safety layer (inference only; during training the
        # brightness penalty acts directly on the raw output).  Tone/contrast
        # are mean-preserving, but the head can still drift brighter on dark
        # scenes.  Anchor the output L* mean to the HVI base (+0.04 allowance)
        # instead of forcing every image towards the same mean, otherwise dark
        # grass/rooms get washed out.  A few damped gamma steps converge
        # without the overshoot of a single RGB gamma (L* is nonlinear in RGB).
        if self.project:
            l_base = lab_l_torch(base).mean(dim=(2, 3), keepdim=True)
            target = (l_base + 0.04).clamp(0.22, 0.44)
            projected = out
            for _ in range(4):
                l_out = lab_l_torch(projected).mean(dim=(2, 3), keepdim=True)
                gamma = (1.0 + (l_out - target) / l_out.clamp_min(0.10)).clamp(0.70, 1.50)
                projected = projected.clamp_min(1e-4) ** gamma.detach()
            if self.straight_through:
                # Forward: use the anchored image (same as inference).
                # Backward: identity, avoiding the huge gradients of 4 nested
                # gamma powers while still training the output actually scored.
                out = out + (projected - out).detach()
            else:
                out = projected
        return out, theta


def tone_forward(base: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Apply five global tone parameters predicted by the head.

    theta[:, 0] gamma      -> 0.85 .. 1.20
    theta[:, 1] exposure   -> -0.04 .. 0.04
    theta[:, 2] contrast   -> 0.95 .. 1.30 (around the image mean, so it does
                              not wash out bright scenes)
    theta[:, 3] saturation -> 0.90 .. 1.15
    theta[:, 4] blend      -> 0.60 .. 1.00 with the original base
    """
    gamma = 0.85 + 0.35 * torch.sigmoid(theta[:, 0])
    exposure = 0.04 * torch.tanh(theta[:, 1])
    contrast = 0.95 + 0.35 * torch.sigmoid(theta[:, 2])
    saturation = 0.90 + 0.25 * torch.sigmoid(theta[:, 3])
    blend = 0.60 + 0.40 * torch.sigmoid(theta[:, 4])

    shape = (-1, 1, 1, 1)
    x = (base + exposure.view(shape)).clamp(0, 1) ** gamma.view(shape)
    # Mean-preserving contrast: bright walls stay at the same exposure while
    # mid-tone separation (and therefore CI) increases.
    mu = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).mean(
        dim=(2, 3), keepdim=True
    )
    x = ((x - mu) * contrast.view(shape) + mu).clamp(0, 1)
    l = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = (l + saturation.view(shape) * (x - l)).clamp(0, 1)
    x = blend.view(shape) * x + (1.0 - blend.view(shape)) * base
    return x.clamp(0.0, 1.0)
