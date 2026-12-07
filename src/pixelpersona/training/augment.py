"""Differentiable Augmentation (DiffAugment) for GAN training stability.

Reference: Zhao et al., "Differentiable Augmentation for Data-Efficient GAN Training"
(NeurIPS 2020). Applies differentiable color, translation, and cutout augmentations
identically to real and fake batches so the discriminator does not memorize training images.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _rand_brightness(x: torch.Tensor) -> torch.Tensor:
    shift = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) - 0.5
    return x + shift * 0.4


def _rand_saturation(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=1, keepdim=True)
    scale = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) * 1.4 + 0.3
    return (x - mean) * scale + mean


def _rand_contrast(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    scale = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) + 0.5
    return (x - mean) * scale + mean


def _rand_translation(x: torch.Tensor, ratio: float = 0.1) -> torch.Tensor:
    b, _, h, w = x.shape
    shift_x = int(h * ratio + 0.5)
    shift_y = int(w * ratio + 0.5)
    tx = torch.randint(-shift_x, shift_x + 1, size=(b, 1, 1), device=x.device)
    ty = torch.randint(-shift_y, shift_y + 1, size=(b, 1, 1), device=x.device)

    grid_b, grid_x, grid_y = torch.meshgrid(
        torch.arange(b, device=x.device),
        torch.arange(h, device=x.device),
        torch.arange(w, device=x.device),
        indexing="ij",
    )
    grid_x = torch.clamp(grid_x + tx + 1, 0, h + 1)
    grid_y = torch.clamp(grid_y + ty + 1, 0, w + 1)
    x_pad = F.pad(x, (1, 1, 1, 1))
    return x_pad.permute(0, 2, 3, 1)[grid_b, grid_x, grid_y].permute(0, 3, 1, 2).contiguous()


def _rand_cutout(x: torch.Tensor, ratio: float = 0.25) -> torch.Tensor:
    b, _, h, w = x.shape
    cut_h = max(1, int(h * ratio + 0.5))
    cut_w = max(1, int(w * ratio + 0.5))
    ox = torch.randint(0, h + (1 - cut_h % 2), size=(b, 1, 1), device=x.device)
    oy = torch.randint(0, w + (1 - cut_w % 2), size=(b, 1, 1), device=x.device)

    grid_b, grid_x, grid_y = torch.meshgrid(
        torch.arange(b, device=x.device),
        torch.arange(cut_h, device=x.device),
        torch.arange(cut_w, device=x.device),
        indexing="ij",
    )
    grid_x = torch.clamp(grid_x + ox - cut_h // 2, min=0, max=h - 1)
    grid_y = torch.clamp(grid_y + oy - cut_w // 2, min=0, max=w - 1)
    mask = torch.ones(b, h, w, dtype=x.dtype, device=x.device)
    mask[grid_b, grid_x, grid_y] = 0.0
    return x * mask.unsqueeze(1)


def diff_augment(
    x: torch.Tensor,
    policy: tuple[str, ...] = ("color", "translation", "cutout"),
) -> torch.Tensor:
    """Apply differentiable augmentations while preserving gradients to the generator."""
    out = x
    if "color" in policy:
        out = _rand_brightness(out)
        out = _rand_saturation(out)
        out = _rand_contrast(out)
    if "translation" in policy:
        out = _rand_translation(out)
    if "cutout" in policy:
        out = _rand_cutout(out)
    return out
