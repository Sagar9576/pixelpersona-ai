"""Unit tests for latent-space sampling, truncation, SLERP, and arithmetic."""

from __future__ import annotations

import torch

from pixelpersona.inference.latent import latent_arithmetic, sample_latent, slerp, slerp_sequence


def test_sample_latent_determinism_and_truncation() -> None:
    z1 = sample_latent(batch=4, latent_dim=128, seed=123, truncation=0.7)
    z2 = sample_latent(batch=4, latent_dim=128, seed=123, truncation=0.7)
    assert torch.allclose(z1, z2)
    assert z1.abs().max().item() <= 2.5 * 0.7 + 1e-5


def test_slerp_preserves_endpoints_and_norm() -> None:
    z0 = sample_latent(1, 100, seed=1)
    z1 = sample_latent(1, 100, seed=2)
    # Normalize both to identical radius to test hypersphere preservation
    z0 = z0 / z0.norm() * 10.0
    z1 = z1 / z1.norm() * 10.0

    mid = slerp(z0, z1, 0.5)
    assert torch.allclose(slerp(z0, z1, 0.0), z0, atol=1e-4)
    assert torch.allclose(slerp(z0, z1, 1.0), z1, atol=1e-4)
    assert abs(mid.norm().item() - 10.0) < 1e-3


def test_slerp_sequence_shape() -> None:
    z0 = sample_latent(1, 64, seed=10)
    z1 = sample_latent(1, 64, seed=20)
    seq, alphas = slerp_sequence(z0, z1, steps=8, method="slerp")
    assert seq.shape == (8, 64)
    assert len(alphas) == 8
    assert alphas[0] == 0.0 and alphas[-1] == 1.0


def test_latent_arithmetic_norm_preservation() -> None:
    z_a = sample_latent(1, 64, seed=1)
    z_b = sample_latent(1, 64, seed=2)
    z_c = sample_latent(1, 64, seed=3)
    res = latent_arithmetic(z_a, z_b, z_c, renormalize=True)
    assert abs(res.norm().item() - z_a.norm().item()) < 1e-4
