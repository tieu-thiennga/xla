"""Reusable training loops for the refinement head and the from-scratch backbone.

Both loops are used by

* ``src/pipeline/02_train_head.py`` / ``src/pipeline/10_train_scratch.py`` (CLI)
* ``main.ipynb`` (notebook runs the same code so the printed progress is real)

Keeping the loops here avoids a notebook-only copy of the training logic and
makes the notebook a faithful, one-file overview of the whole project.
"""

from __future__ import annotations

import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import CachedPairDataset, PairedDataset, list_pairs, split_train_val
from src.losses import (
    SSIMLoss,
    detail_loss,
    flat_noise_loss,
    gradient_loss,
    lab_l_torch,
    luma,
    metric_loss,
    quality_penalty,
)
from src.metrics import compute_metrics, zbar
from src.models.refinement import RefinementHead
from src.models.retinex import RetinexUNet
from src.models.scratch import ScratchUNet
from src.utils import ensure_dir, get_device, save_json, seed_all

# --------------------------------------------------------------------------- #
# Refinement head
# --------------------------------------------------------------------------- #


@torch.no_grad()
def validate_head(model, loader, device, ssim_fn):
    """Full-resolution validation of the head (same path as inference)."""
    model.eval()
    prev_project = model.project
    model.project = True
    metrics, gt_metrics, clips = [], [], []
    rec, n = 0.0, 0
    for low, base, gt, _ in loader:
        low, base, gt = low.to(device), base.to(device), gt.to(device)
        out, _ = model(base, low)
        rec += float(F.l1_loss(out, gt)) + 0.3 * float(ssim_fn(out, gt))
        n += 1
        for i in range(out.shape[0]):
            arr = (out[i].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).clip(0, 255)
            rgb = arr.astype(np.uint8)
            metrics.append(compute_metrics(rgb))
            gt_arr = (gt[i].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).clip(0, 255)
            gt_metrics.append(compute_metrics(gt_arr.astype(np.uint8)))
            g = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).round()
            clips.append(float(((g <= 1) | (g >= 254)).mean()))
    m = np.mean(metrics, axis=0)
    gt_m = np.mean(gt_metrics, axis=0)
    model.project = prev_project
    return {
        "rec": rec / max(n, 1),
        "metrics": m,
        "zbar": zbar(m),
        "clip": float(np.mean(clips)),
        "clip_p95": float(np.percentile(clips, 95)),
        "ag_ratio": float(m[3] / max(gt_m[3], 1e-6)),
    }


def train_head(
    root,
    data: str | Path | None = None,
    cache_dir: str | Path | None = None,
    out_path: str | Path | None = None,
    width: int = 32,
    epochs: int = 30,
    stage1: int = 10,
    ramp: int = 5,
    metric_weight: float = 0.10,
    quality_weight: float = 1.0,
    band_weight: float = 2.0,
    detail_weight: float = 2.0,
    batch: int = 8,
    crop: int = 256,
    lr: float = 1e-4,
    workers: int = 4,
    device=None,
    seed: int = 42,
    val_every: int = 1,
    resume: str | Path | None = None,
    reset_best: bool = False,
    max_clip: float = 0.015,
    max_mli: float = 0.440,
    max_ag_ratio: float = 2.8,
    max_pairs: int = 0,
):
    """Train the metric-aware refinement head on cached backbone outputs.

    Returns a dict with ``model`` (best safe weights loaded), ``history``,
    ``best_z``, ``best_epoch`` and ``out_path``.
    """
    root = Path(root)
    data = Path(data or (root / "data" / "LOL-v2" / "Real_captured"))
    cache_dir = Path(cache_dir or (root / "output" / "cache" / "base_train"))
    out_path = Path(out_path or (root / "output" / "checkpoints" / "refinement_head.pth"))

    seed_all(seed)
    device = get_device(device)
    print("device:", device)

    pairs = list_pairs(data, "Train")
    if max_pairs:
        pairs = pairs[:max_pairs]
    train_pairs, val_pairs = split_train_val(pairs, val_every=8)
    print(f"train={len(train_pairs)}  val={len(val_pairs)}  cache={cache_dir}")

    train_loader = DataLoader(
        CachedPairDataset(train_pairs, cache_dir, crop=crop, train=True),
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        pin_memory=False,
        drop_last=True,
        persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        CachedPairDataset(val_pairs, cache_dir, crop=0, train=False),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model = RefinementHead(width=width, project=True, straight_through=True).to(device)
    resume_z = -1e9
    if resume:
        ckpt = torch.load(str(resume), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        resume_z = float(ckpt.get("val_z", -1e9))
        print(f"resumed {resume} (epoch {ckpt.get('epoch')}, val_z={resume_z:+.3f})")
        if reset_best:
            resume_z = -1e9
            print("resetting best_z: the new objective/architecture is not comparable")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"head parameters: {n_params / 1e6:.3f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    ssim_fn = SSIMLoss().to(device)

    ensure_dir(out_path.parent)
    stage1_path = out_path.with_name(out_path.stem + "_stage1.pth")

    history = []
    best_z = resume_z
    best_epoch = None
    best_state = None
    last_val = None
    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        running, running_metric, steps = 0.0, 0.0, 0

        if epoch < stage1:
            metric_w = 0.0
        else:
            metric_w = metric_weight * min(1.0, (epoch - stage1 + 1) / max(ramp, 1))

        for low, base, gt, _ in tqdm(
            train_loader,
            desc=f"epoch {epoch + 1}/{epochs}",
            ncols=80,
            leave=False,
            disable=not sys.stderr.isatty(),
        ):
            low, base, gt = low.to(device), base.to(device), gt.to(device)
            out, _ = model(base, low)
            loss_rec = F.l1_loss(out, gt) + 0.3 * ssim_fn(out, gt)
            loss = loss_rec + detail_weight * detail_loss(out, gt)
            ml_val = 0.0
            if metric_w > 0:
                ml, _ = metric_loss(out, band_weight=band_weight)
                q = quality_penalty(out, base, gt)
                loss = loss + metric_w * ml + quality_weight * q
                ml_val = float(ml.detach())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running += float(loss_rec.detach())
            running_metric += ml_val
            steps += 1

        scheduler.step()
        train_rec = running / max(steps, 1)
        train_ml = running_metric / max(steps, 1)
        dt = time.time() - t0
        msg = (
            f"epoch {epoch + 1:02d} | rec={train_rec:.4f} metric={train_ml:+.3f} "
            f"w={metric_w:.3f} | {dt:.1f}s"
        )

        val = None
        if (epoch + 1) % val_every == 0 or epoch + 1 == epochs:
            val = validate_head(model, val_loader, device, ssim_fn)
            last_val = val
            m = val["metrics"]
            msg += (
                f" | val rec={val['rec']:.4f} z={val['zbar']:+.3f} "
                f"clip={val['clip'] * 100:.2f}% (p95={val['clip_p95'] * 100:.2f}%) "
                f"AGx={val['ag_ratio']:.2f} "
                f"(MLI={m[0]:.3f} CI={m[1]:.3f} E={m[2]:.3f} AG={m[3]:.4f})"
            )
            safe = (
                m[0] <= max_mli
                and val["clip"] <= max_clip
                and val["ag_ratio"] <= max_ag_ratio
            )
            if epoch + 1 >= stage1 and val["zbar"] > best_z and safe:
                best_z = val["zbar"]
                best_epoch = epoch + 1
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
                torch.save(
                    {
                        "model": model.state_dict(),
                        "width": width,
                        "epoch": epoch + 1,
                        "val_z": val["zbar"],
                        "args": {
                            "data": str(data),
                            "cache": str(cache_dir),
                            "out": str(out_path),
                            "width": width,
                            "epochs": epochs,
                            "stage1": stage1,
                            "ramp": ramp,
                            "metric_weight": metric_weight,
                            "quality_weight": quality_weight,
                            "band_weight": band_weight,
                            "detail_weight": detail_weight,
                            "batch": batch,
                            "crop": crop,
                            "lr": lr,
                            "workers": workers,
                            "device": str(device),
                            "seed": seed,
                            "val_every": val_every,
                            "resume": str(resume) if resume else None,
                        },
                    },
                    out_path,
                )
                msg += " -> saved"
            elif epoch + 1 < stage1:
                msg += " (stage1)"
            elif val["zbar"] > best_z:
                msg += " (rejected: too bright/clipped/noisy)"
            if epoch + 1 == stage1:
                torch.save(
                    {"model": model.state_dict(), "width": width, "epoch": epoch + 1},
                    stage1_path,
                )
                msg += f" | stage1 -> {stage1_path.name}"
        print(msg)

        history.append(
            {
                "epoch": epoch + 1,
                "train_rec": train_rec,
                "train_metric_loss": train_ml,
                "metric_weight": metric_w,
                "val_rec": val["rec"] if val else None,
                "val_z": val["zbar"] if val else None,
                "val_metrics": val["metrics"].tolist() if val else None,
                "val_clip": val["clip"] if val else None,
                "val_clip_p95": val["clip_p95"] if val else None,
                "val_ag_ratio": val["ag_ratio"] if val else None,
            }
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"best safe checkpoint: epoch {best_epoch} | val z={best_z:+.3f}")
    elif not out_path.exists() and stage1_path.exists():
        shutil.copyfile(stage1_path, out_path)
        print("no safe metric-aware checkpoint; falling back to stage-1 weights")
        ckpt = torch.load(str(out_path), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        best_z = -1e9
    save_json(out_path.with_suffix(".history.json"), history)
    print(f"checkpoint saved -> {out_path}")
    model.eval()
    return {
        "model": model,
        "history": history,
        "best_z": best_z if best_state is not None else None,
        "best_epoch": best_epoch,
        "last_val": last_val,
        "out_path": out_path,
        "n_params": n_params,
        "val_metrics": last_val["metrics"] if last_val else None,
    }


# --------------------------------------------------------------------------- #
# From-scratch backbone
# --------------------------------------------------------------------------- #


def _chroma(x: torch.Tensor) -> torch.Tensor:
    return x - luma(x)


@torch.no_grad()
def validate_scratch(model, loader, device, ssim_fn):
    model.eval()
    metrics, gt_metrics, psnrs, clips, ssims = [], [], [], [], []
    for low, gt, _ in loader:
        low, gt = low.to(device), gt.to(device)
        out = model(low)
        for i in range(out.shape[0]):
            rgb = (out[i].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
            gtrgb = (gt[i].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
            metrics.append(compute_metrics(rgb))
            gt_metrics.append(compute_metrics(gtrgb))
            psnrs.append(-10.0 * math.log10(max(float(F.mse_loss(out[i], gt[i])), 1e-12)))
            g = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).round()
            clips.append(float(((g <= 1) | (g >= 254)).mean()))
            ssims.append(1.0 - float(ssim_fn(out[i : i + 1], gt[i : i + 1])))
    m = np.mean(metrics, axis=0)
    gt_m = np.mean(gt_metrics, axis=0)
    return {
        "metrics": m,
        "gt_metrics": gt_m,
        "zbar": zbar(m),
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "clip": float(np.mean(clips)),
        "ag_ratio": float(m[3] / max(gt_m[3], 1e-6)),
    }


def train_scratch(
    root,
    data: str | Path | None = None,
    out_path: str | Path | None = None,
    width: int = 32,
    output_mode: str = "gamma_res",
    local_scale: float = 0.20,
    epochs: int = 60,
    stage1: int = 15,
    ramp: int = 5,
    metric_weight: float = 0.05,
    quality_weight: float = 1.0,
    exposure_weight: float = 20.0,
    band_weight: float = 2.0,
    detail_weight: float = 4.0,
    grad_weight: float = 3.0,
    ssim_weight: float = 0.5,
    chroma_weight: float = 0.5,
    batch: int = 8,
    crop: int = 256,
    lr: float = 2e-4,
    workers: int = 4,
    device=None,
    seed: int = 42,
    val_every: int = 2,
    max_clip: float = 0.015,
    max_mli: float = 0.440,
    max_ag_ratio: float = 2.6,
    max_pairs: int = 0,
    target_dir: str | Path | None = None,
):
    """Train the from-scratch U-Net backbone (no external pretrained weights)."""
    root = Path(root)
    data = Path(data or (root / "data" / "LOL-v2" / "Real_captured"))
    out_path = Path(out_path or (root / "output" / "checkpoints" / "scratch_base.pth"))

    seed_all(seed)
    device = get_device(device)
    print("device:", device)

    pairs = list_pairs(data, "Train")
    if max_pairs:
        pairs = pairs[:max_pairs]
    train_pairs, val_pairs = split_train_val(pairs, val_every=8)
    print(f"train={len(train_pairs)}  val={len(val_pairs)}")

    train_loader = DataLoader(
        PairedDataset(train_pairs, crop=crop, train=True, target_dir=target_dir),
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        pin_memory=False,
        drop_last=True,
        persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        PairedDataset(val_pairs, crop=0, train=False),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model = ScratchUNet(width=width, output_mode=output_mode, local_scale=local_scale).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"scratch backbone: {n_params / 1e6:.3f}M params")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    ssim_fn = SSIMLoss().to(device)

    ensure_dir(out_path.parent)
    stage1_path = out_path.with_name(out_path.stem + "_stage1.pth")

    best_z = -1e9
    best_state = best_epoch = None
    best_any_z = -1e9
    best_any_state = best_any_epoch = None
    history = []
    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        metric_w = 0.0
        if epoch >= stage1:
            metric_w = metric_weight * min(1.0, (epoch - stage1 + 1) / max(ramp, 1))

        running, running_metric, steps = 0.0, 0.0, 0
        for low, gt, _ in tqdm(
            train_loader,
            desc=f"epoch {epoch + 1}/{epochs}",
            ncols=80,
            leave=False,
            disable=not sys.stderr.isatty(),
        ):
            low, gt = low.to(device), gt.to(device)
            out = model(low)
            loss = (
                F.l1_loss(out, gt)
                + ssim_weight * ssim_fn(out, gt)
                + detail_weight * detail_loss(out, gt)
                + grad_weight * gradient_loss(out, gt)
                + chroma_weight * F.l1_loss(_chroma(out), _chroma(gt))
            )
            # Global exposure anchor: keep mean L* close to GT, otherwise a
            # from-scratch regressor collapses to the dataset mean.
            loss = loss + exposure_weight * (
                lab_l_torch(out).mean() - lab_l_torch(gt).mean()
            ) ** 2

            ml_val = 0.0
            if metric_w > 0:
                ml, _ = metric_loss(out, band_weight=band_weight)
                loss = loss + metric_w * ml + quality_weight * quality_penalty(out, gt, gt)
                ml_val = float(ml.detach())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running += float(F.l1_loss(out.detach(), gt))
            running_metric += ml_val
            steps += 1

        scheduler.step()
        dt = time.time() - t0
        msg = (
            f"epoch {epoch + 1:02d} | l1={running / max(steps, 1):.4f} "
            f"metric={running_metric / max(steps, 1):+.3f} w={metric_w:.3f} | {dt:.1f}s"
        )

        do_val = (epoch + 1) % val_every == 0 or epoch + 1 == epochs
        if do_val:
            v = validate_scratch(model, val_loader, device, ssim_fn)
            m = v["metrics"]
            msg += (
                f" | val z={v['zbar']:+.3f} psnr={v['psnr']:.2f} ssim={v['ssim']:.3f} "
                f"clip={v['clip'] * 100:.2f}% AGx={v['ag_ratio']:.2f} "
                f"(MLI={m[0]:.3f} CI={m[1]:.3f} E={m[2]:.3f} AG={m[3]:.4f})"
            )
            safe = (
                m[0] <= max_mli
                and v["clip"] <= max_clip
                and v["ag_ratio"] <= max_ag_ratio
            )
            if v["zbar"] > best_z and safe:
                best_z = v["zbar"]
                best_epoch = epoch + 1
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
                msg += " -> saved"
            elif v["zbar"] > best_z:
                msg += " (rejected: too bright/clipped/noisy)"

            # Keep the best checkpoint regardless of the safety gate; it is
            # used only if no safe epoch exists, so a run never dies empty.
            if v["zbar"] > best_any_z:
                best_any_z = v["zbar"]
                best_any_epoch = epoch + 1
                best_any_state = {
                    k: t.detach().cpu().clone() for k, t in model.state_dict().items()
                }

            if epoch + 1 == stage1:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "width": width,
                        "output_mode": output_mode,
                        "local_scale": local_scale,
                        "epoch": epoch + 1,
                    },
                    stage1_path,
                )
                msg += f" | stage1 -> {stage1_path.name}"

            history.append(
                {
                    "epoch": epoch + 1,
                    "metric_weight": metric_w,
                    "val_z": v["zbar"],
                    "val_psnr": v["psnr"],
                    "val_ssim": v["ssim"],
                    "val_clip": v["clip"],
                    "val_ag_ratio": v["ag_ratio"],
                    "val_metrics": m.tolist(),
                }
            )
        print(msg)

    if best_state is not None:
        chosen_state, chosen_epoch, chosen_z = best_state, best_epoch, best_z
        label = "safe"
    elif best_any_state is not None:
        chosen_state, chosen_epoch, chosen_z = best_any_state, best_any_epoch, best_any_z
        label = "best (outside safety band; use head/guard to correct)"
    elif stage1_path.exists():
        shutil.copyfile(stage1_path, out_path)
        print(f"no metric-aware checkpoint; falling back to stage-1 weights: {out_path}")
        chosen_state = None
    else:
        chosen_state = None
        print("WARNING: no checkpoint was saved")

    if chosen_state is not None:
        torch.save(
            {
                "model": chosen_state,
                "width": width,
                "output_mode": output_mode,
                "local_scale": local_scale,
                "epoch": chosen_epoch,
                "val_z": chosen_z,
                "args": {
                    "data": str(data),
                    "out": str(out_path),
                    "width": width,
                    "output_mode": output_mode,
                    "local_scale": local_scale,
                    "epochs": epochs,
                    "stage1": stage1,
                    "ramp": ramp,
                    "seed": seed,
                },
            },
            out_path,
        )
        model.load_state_dict(chosen_state)
        print(f"[{label}] val z={chosen_z:+.3f}; checkpoint: {out_path}")
    save_json(out_path.with_suffix(".history.json"), history)
    model.eval()
    return {
        "model": model,
        "history": history,
        "best_z": chosen_z if chosen_state is not None else None,
        "best_epoch": chosen_epoch if chosen_state is not None else None,
        "out_path": out_path,
        "n_params": n_params,
    }


# --------------------------------------------------------------------------- #
# Retinex-inspired backbone
# --------------------------------------------------------------------------- #


def train_retinex(
    root,
    data: str | Path | None = None,
    out_path: str | Path | None = None,
    width: int = 32,
    gamma0: float = 0.45,
    out_scale: float = 0.40,
    illum_kernel: int = 15,
    feature_smooth: int = 3,
    epochs: int = 60,
    stage1: int = 20,
    ramp: int = 5,
    metric_weight: float = 0.08,
    quality_weight: float = 1.0,
    exposure_weight: float = 20.0,
    band_weight: float = 2.0,
    detail_weight: float = 4.0,
    grad_weight: float = 3.0,
    ssim_weight: float = 0.5,
    chroma_weight: float = 0.5,
    delta_weight: float = 0.005,
    noise_weight: float = 0.0,
    init_path: str | Path | None = None,
    batch: int = 8,
    crop: int = 256,
    lr: float = 2e-4,
    workers: int = 4,
    device=None,
    seed: int = 42,
    val_every: int = 2,
    max_clip: float = 0.015,
    max_mli: float = 0.440,
    max_ag_ratio: float = 2.8,
    max_pairs: int = 0,
):
    """Train the Retinex-inspired U-Net backbone (no pretrained weights).

    The model predicts a bounded full-image residual on top of a fixed
    illumination-normalised (gamma-lifted) prior; the refinement head + guard
    are unchanged and run on the cached output exactly as for HVI/scratch.
    """
    root = Path(root)
    data = Path(data or (root / "data" / "LOL-v2" / "Real_captured"))
    out_path = Path(out_path or (root / "output" / "checkpoints" / "retinex_base.pth"))

    seed_all(seed)
    device = get_device(device)
    print("device:", device)

    pairs = list_pairs(data, "Train")
    if max_pairs:
        pairs = pairs[:max_pairs]
    train_pairs, val_pairs = split_train_val(pairs, val_every=8)
    print(f"train={len(train_pairs)}  val={len(val_pairs)}")

    train_loader = DataLoader(
        PairedDataset(train_pairs, crop=crop, train=True),
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        pin_memory=False,
        drop_last=True,
        persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        PairedDataset(val_pairs, crop=0, train=False),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model = RetinexUNet(
        width=width,
        gamma0=gamma0,
        out_scale=out_scale,
        illum_kernel=illum_kernel,
        feature_smooth=feature_smooth,
    ).to(device)
    if init_path:
        ckpt = torch.load(str(init_path), map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        # Backward compatibility with older gamma parameter shapes.
        if "gamma0" in state:
            if state["gamma0"].numel() == 3:
                state["gamma0"] = state["gamma0"].mean().reshape(())
            elif state["gamma0"].numel() == 1:
                state["gamma0"] = state["gamma0"].reshape(())
        model.load_state_dict(state, strict=True)
        print(f"initialised backbone from {init_path}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"retinex backbone: {n_params / 1e6:.3f}M params")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    ssim_fn = SSIMLoss().to(device)

    ensure_dir(out_path.parent)
    stage1_path = out_path.with_name(out_path.stem + "_stage1.pth")

    best_z = -1e9
    best_state = best_epoch = None
    best_any_z = -1e9
    best_any_state = best_any_epoch = None
    history = []
    chosen_z = None
    chosen_epoch = None
    chosen_state = None

    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        metric_w = 0.0
        if epoch >= stage1:
            metric_w = metric_weight * min(1.0, (epoch - stage1 + 1) / max(ramp, 1))

        running, running_metric, steps = 0.0, 0.0, 0
        for low, gt, _ in tqdm(
            train_loader,
            desc=f"epoch {epoch + 1}/{epochs}",
            ncols=80,
            leave=False,
            disable=not sys.stderr.isatty(),
        ):
            low, gt = low.to(device), gt.to(device)
            out, aux = model(low, return_aux=True)
            loss = (
                F.l1_loss(out, gt)
                + ssim_weight * ssim_fn(out, gt)
                + detail_weight * detail_loss(out, gt)
                + grad_weight * gradient_loss(out, gt)
                + chroma_weight * F.l1_loss(_chroma(out), _chroma(gt))
            )
            # Global exposure anchor: keep mean L* close to GT.
            loss = loss + exposure_weight * (
                lab_l_torch(out).mean() - lab_l_torch(gt).mean()
            ) ** 2
            # Keep the additive residual small so the CNN cannot drift back
            # towards the noisy-input solution; the gamma prior already
            # provides a clean, exposure-correct starting point.
            loss = loss + delta_weight * aux["delta"].abs().mean()
            # Gamma-lifting multiplies sensor grain; without an explicit term
            # the network reproduces it because doing so slightly lowers L1.
            if noise_weight > 0:
                loss = loss + noise_weight * flat_noise_loss(out, gt)

            ml_val = 0.0
            if metric_w > 0:
                ml, _ = metric_loss(out, band_weight=band_weight)
                loss = loss + metric_w * ml + quality_weight * quality_penalty(out, gt, gt)
                ml_val = float(ml.detach())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running += float(F.l1_loss(out.detach(), gt))
            running_metric += ml_val
            steps += 1

        scheduler.step()
        dt = time.time() - t0
        msg = (
            f"epoch {epoch + 1:02d} | l1={running / max(steps, 1):.4f} "
            f"metric={running_metric / max(steps, 1):+.3f} w={metric_w:.3f} | {dt:.1f}s"
        )

        do_val = (epoch + 1) % val_every == 0 or epoch + 1 == epochs
        if do_val:
            v = validate_scratch(model, val_loader, device, ssim_fn)
            m = v["metrics"]
            msg += (
                f" | val z={v['zbar']:+.3f} psnr={v['psnr']:.2f} ssim={v['ssim']:.3f} "
                f"clip={v['clip'] * 100:.2f}% AGx={v['ag_ratio']:.2f} "
                f"(MLI={m[0]:.3f} CI={m[1]:.3f} E={m[2]:.3f} AG={m[3]:.4f})"
            )
            safe = (
                m[0] <= max_mli
                and v["clip"] <= max_clip
                and v["ag_ratio"] <= max_ag_ratio
            )
            if v["zbar"] > best_z and safe:
                best_z = v["zbar"]
                best_epoch = epoch + 1
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
                msg += " -> saved"
            elif v["zbar"] > best_z:
                msg += " (rejected: too bright/clipped/noisy)"

            if v["zbar"] > best_any_z:
                best_any_z = v["zbar"]
                best_any_epoch = epoch + 1
                best_any_state = {
                    k: t.detach().cpu().clone() for k, t in model.state_dict().items()
                }

            if epoch + 1 == stage1:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "width": width,
                        "gamma0": gamma0,
                        "out_scale": out_scale,
                        "illum_kernel": illum_kernel,
                        "feature_smooth": feature_smooth,
                        "epoch": epoch + 1,
                    },
                    stage1_path,
                )
                msg += f" | stage1 -> {stage1_path.name}"

            history.append(
                {
                    "epoch": epoch + 1,
                    "metric_weight": metric_w,
                    "val_z": v["zbar"],
                    "val_psnr": v["psnr"],
                    "val_ssim": v["ssim"],
                    "val_clip": v["clip"],
                    "val_ag_ratio": v["ag_ratio"],
                    "val_metrics": m.tolist(),
                }
            )
        print(msg)

    if best_state is not None:
        chosen_state, chosen_epoch, chosen_z = best_state, best_epoch, best_z
        label = "safe"
    elif best_any_state is not None:
        chosen_state, chosen_epoch, chosen_z = best_any_state, best_any_epoch, best_any_z
        label = "best (outside safety band; use head/guard to correct)"
    elif stage1_path.exists():
        shutil.copyfile(stage1_path, out_path)
        print(f"no metric-aware checkpoint; falling back to stage-1 weights: {out_path}")
        chosen_state = None
    else:
        chosen_state = None
        print("WARNING: no checkpoint was saved")

    if chosen_state is not None:
        torch.save(
            {
                "model": chosen_state,
                "width": width,
                "gamma0": gamma0,
                "out_scale": out_scale,
                "illum_kernel": illum_kernel,
                "feature_smooth": feature_smooth,
                "epoch": chosen_epoch,
                "val_z": chosen_z,
                "args": {
                    "data": str(data),
                    "out": str(out_path),
                    "width": width,
                    "gamma0": gamma0,
                    "out_scale": out_scale,
                    "illum_kernel": illum_kernel,
                    "feature_smooth": feature_smooth,
                    "epochs": epochs,
                    "stage1": stage1,
                    "ramp": ramp,
                    "noise_weight": noise_weight,
                    "init": str(init_path) if init_path else None,
                    "seed": seed,
                },
            },
            out_path,
        )
        model.load_state_dict(chosen_state)
        print(f"[{label}] val z={chosen_z:+.3f}; checkpoint: {out_path}")
    save_json(out_path.with_suffix(".history.json"), history)
    model.eval()
    return {
        "model": model,
        "history": history,
        "best_z": chosen_z if chosen_state is not None else None,
        "best_epoch": chosen_epoch if chosen_state is not None else None,
        "out_path": out_path,
        "n_params": n_params,
    }
