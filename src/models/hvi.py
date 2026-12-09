"""Thin wrapper around HVI-CIDNet (CVPR 2025).

The upstream code lives in ``src/third_party/HVI-CIDNet``.  We only use it for
inference; the refinement head and test-time optimisation are our additions.

Official LOL-v2-real checkpoints are loaded with the same post-processing the
authors use in ``eval.py`` (``gated2=True`` and ``alpha=0.8`` for best_PSNR).
The input is expected in RGB, float32, [0, 1], shape (B, 3, H, W).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

SRC = Path(__file__).resolve().parents[1]
HVI_REPO = SRC / "third_party" / "HVI-CIDNet"
if str(HVI_REPO) not in sys.path:
    sys.path.insert(0, str(HVI_REPO))

from net.CIDNet import CIDNet  # noqa: E402  (after sys.path setup)


def _pad_to_multiple(x: torch.Tensor, multiple: int = 8) -> tuple[torch.Tensor, int, int]:
    h, w = x.shape[-2:]
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


class HVIEnhancer:
    def __init__(
        self,
        weights: str | Path,
        device: str | torch.device = "cpu",
        alpha: float = 0.8,
    ) -> None:
        self.device = torch.device(device)
        self.model = CIDNet()
        state = torch.load(str(weights), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        # Strip a possible DataParallel prefix.
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)

        # LOL-v2-real evaluation mode used by the authors.
        self.model.trans.gated = False
        self.model.trans.gated2 = True
        self.model.trans.alpha = float(alpha)

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) RGB in [0, 1]. Returns same shape in [0, 1]."""
        x = x.to(self.device, dtype=torch.float32)
        xp, h, w = _pad_to_multiple(x, 8)
        y = self.model(xp)
        y = y[..., :h, :w]
        return y.clamp(0.0, 1.0)
