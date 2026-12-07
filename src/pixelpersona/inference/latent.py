"""Latent-space sampling, truncation, SLERP interpolation, and vector arithmetic."""

from __future__ import annotations

import numpy as np
import torch


def sample_latent(
    batch: int,
    latent_dim: int,
    seed: int | None = None,
    truncation: float = 1.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample Gaussian latent vectors with optional truncation trick (psi).

    Lower ``truncation`` (e.g., 0.5–0.8) trades diversity for higher perceptual
    realism and fewer extreme artifacts by pulling samples toward the distribution mean.
    """
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed))
    else:
        gen.seed()

    z = torch.randn(batch, latent_dim, generator=gen, dtype=torch.float32)
    psi = float(np.clip(truncation, 0.05, 2.0))
    if psi != 1.0:
        # Smooth truncation: clamp extreme tails then scale toward origin
        z = torch.clamp(z, -2.5, 2.5) * psi
    return z.to(device)


def lerp(z_start: torch.Tensor, z_end: torch.Tensor, alpha: float) -> torch.Tensor:
    """Linear interpolation between two latent vectors."""
    return (1.0 - alpha) * z_start + alpha * z_end


def slerp(
    z_start: torch.Tensor,
    z_end: torch.Tensor,
    alpha: float,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Spherical linear interpolation (SLERP) on the Gaussian hypersphere.

    Preserves vector norm through high-dimensional latent space, avoiding the
    washed-out midpoint faces produced by naive linear interpolation.
    """
    z0_norm = torch.linalg.norm(z_start, dim=-1, keepdim=True).clamp_min(eps)
    z1_norm = torch.linalg.norm(z_end, dim=-1, keepdim=True).clamp_min(eps)
    u0 = z_start / z0_norm
    u1 = z_end / z1_norm

    dot = torch.sum(u0 * u1, dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)

    # Fall back smoothly to LERP when vectors are nearly collinear
    near_collinear = sin_omega.abs() < 1e-5
    w0 = torch.sin((1.0 - alpha) * omega) / sin_omega.clamp_min(eps)
    w1 = torch.sin(alpha * omega) / sin_omega.clamp_min(eps)

    # Interpolate magnitude smoothly as well
    target_norm = (1.0 - alpha) * z0_norm + alpha * z1_norm
    slerped = (w0 * u0 + w1 * u1) * target_norm
    return torch.where(near_collinear, lerp(z_start, z_end, alpha), slerped)


def slerp_sequence(
    z_start: torch.Tensor,
    z_end: torch.Tensor,
    steps: int = 8,
    method: str = "slerp",
) -> tuple[torch.Tensor, list[float]]:
    """Generate a sequence of interpolated latent vectors across ``steps`` frames."""
    if steps < 2:
        raise ValueError("steps must be >= 2")
    alphas = np.linspace(0.0, 1.0, steps).tolist()
    interp_fn = slerp if method == "slerp" else lerp
    latents = [interp_fn(z_start, z_end, float(a)) for a in alphas]
    return torch.cat(latents, dim=0), alphas


def latent_arithmetic(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    z_c: torch.Tensor,
    weight_b: float = 1.0,
    weight_c: float = 1.0,
    renormalize: bool = True,
) -> torch.Tensor:
    """Compute latent analogy: ``z_a - weight_b * z_b + weight_c * z_c``."""
    out = z_a - weight_b * z_b + weight_c * z_c
    if renormalize:
        target_norm = torch.linalg.norm(z_a, dim=-1, keepdim=True).clamp_min(1e-7)
        cur_norm = torch.linalg.norm(out, dim=-1, keepdim=True).clamp_min(1e-7)
        out = out * (target_norm / cur_norm)
    return out
