"""Dataset helpers for LOL-v2-real (real-captured split)."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def list_pairs(root: str | Path, split: str = "Train") -> list[tuple[Path, Path, str]]:
    """Return (low, normal, stem) triples for a split."""
    root = Path(root)
    low_dir = root / split / "Low"
    normal_dir = root / split / "Normal"
    lows = sorted(low_dir.glob("*.png"))
    pairs = []
    for low in lows:
        normal = normal_dir / low.name.replace("low", "normal")
        if not normal.exists():
            raise FileNotFoundError(f"Missing GT pair for {low}")
        pairs.append((low, normal, low.name))
    return pairs


def split_train_val(
    pairs: list[tuple[Path, Path, str]], val_every: int = 8
) -> tuple[list, list]:
    """Deterministic 7/8 - 1/8 split (every Nth sample is validation)."""
    train, val = [], []
    for i, item in enumerate(pairs):
        (val if i % val_every == 0 else train).append(item)
    return train, val


class PairedDataset(Dataset):
    """Loads (low, GT) pairs with random crops / flips, no cache required."""

    def __init__(
        self,
        pairs: list[tuple[Path, Path, str]],
        crop: int = 256,
        train: bool = True,
        target_dir: str | Path | None = None,
    ) -> None:
        self.pairs = pairs
        self.crop = crop
        self.train = train
        self.target_dir = Path(target_dir) if target_dir else None

    def __len__(self) -> int:
        return len(self.pairs)

    def _read(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int):
        low_path, gt_path, name = self.pairs[idx]
        low = self._read(low_path).astype(np.float32) / 255.0
        target_path = (self.target_dir / name) if self.target_dir else gt_path
        gt = self._read(target_path).astype(np.float32) / 255.0

        h, w = low.shape[:2]
        if self.train:
            if self.crop and self.crop > 0:
                ch = min(self.crop, h)
                cw = min(self.crop, w)
                y = random.randint(0, h - ch)
                x = random.randint(0, w - cw)
                low = low[y : y + ch, x : x + cw]
                gt = gt[y : y + ch, x : x + cw]
            if random.random() < 0.5:
                low, gt = low[:, ::-1], gt[:, ::-1]
            if random.random() < 0.5:
                low, gt = low[::-1], gt[::-1]
            low, gt = np.ascontiguousarray(low), np.ascontiguousarray(gt)

        def to_tensor(x: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(x).permute(2, 0, 1).contiguous()

        return to_tensor(low), to_tensor(gt), name


class CachedPairDataset(Dataset):
    """Loads (low, HVI base, GT) from disk with random crops / flips."""

    def __init__(
        self,
        pairs: list[tuple[Path, Path, str]],
        cache_dir: str | Path,
        crop: int = 256,
        train: bool = True,
    ) -> None:
        self.pairs = pairs
        self.cache_dir = Path(cache_dir)
        self.crop = crop
        self.train = train

    def __len__(self) -> int:
        return len(self.pairs)

    def _read(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int):
        low_path, gt_path, name = self.pairs[idx]
        low = self._read(low_path).astype(np.float32) / 255.0
        gt = self._read(gt_path).astype(np.float32) / 255.0
        base = self._read(self.cache_dir / name).astype(np.float32) / 255.0

        h, w = low.shape[:2]
        if self.train:
            if self.crop and self.crop > 0:
                ch = min(self.crop, h)
                cw = min(self.crop, w)
                y = random.randint(0, h - ch)
                x = random.randint(0, w - cw)
                low = low[y : y + ch, x : x + cw]
                gt = gt[y : y + ch, x : x + cw]
                base = base[y : y + ch, x : x + cw]
            if random.random() < 0.5:
                low, gt, base = low[:, ::-1], gt[:, ::-1], base[:, ::-1]
            if random.random() < 0.5:
                low, gt, base = low[::-1], gt[::-1], base[::-1]
            low, gt, base = np.ascontiguousarray(low), np.ascontiguousarray(gt), np.ascontiguousarray(base)

        def to_tensor(x: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(x).permute(2, 0, 1).contiguous()

        return to_tensor(low), to_tensor(base), to_tensor(gt), name
