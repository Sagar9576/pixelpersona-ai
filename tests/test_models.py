"""Unit tests for PixelPersona v2 Conditional ResGAN, EMA, and Legacy v1 DCGAN."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pixelpersona.config import ModelConfig
from pixelpersona.models.conditional_gan import ConditionalResGenerator, ProjectionDiscriminator
from pixelpersona.models.ema import ModelEMA
from pixelpersona.models.legacy_dcgan import LegacyDCGANGenerator


@pytest.mark.parametrize("image_size", [64, 128])
def test_conditional_resgan_shapes_and_gradients(image_size: int) -> None:
    cfg = ModelConfig(
        image_size=image_size,
        latent_dim=64,
        base_channels=16,
        max_channels=64,
        attributes=["Smiling", "Eyeglasses", "Male"],
    )
    gen = ConditionalResGenerator(cfg)
    disc = ProjectionDiscriminator(cfg)

    z = torch.randn(2, cfg.latent_dim)
    attrs = torch.tensor([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]])

    fake = gen(z, attrs)
    assert fake.shape == (2, 3, image_size, image_size)
    assert fake.min().item() >= -1.0 - 1e-5
    assert fake.max().item() <= 1.0 + 1e-5

    realism, attr_logits = disc(fake, attrs)
    assert realism.shape == (2, 1)
    assert attr_logits is not None
    assert attr_logits.shape == (2, 3)

    loss = -realism.mean() + attr_logits.pow(2).mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in gen.parameters())


def test_unconditional_mode_resgan() -> None:
    cfg = ModelConfig(image_size=64, latent_dim=32, base_channels=16, max_channels=64, attributes=[])
    gen = ConditionalResGenerator(cfg)
    disc = ProjectionDiscriminator(cfg)

    z = torch.randn(2, 32)
    fake = gen(z)
    realism, attr_logits = disc(fake)
    assert fake.shape == (2, 3, 64, 64)
    assert realism.shape == (2, 1)
    assert attr_logits is None


def test_ema_tracks_generator_updates() -> None:
    cfg = ModelConfig(image_size=64, latent_dim=32, base_channels=16, max_channels=64, attributes=[])
    gen = ConditionalResGenerator(cfg)
    ema = ModelEMA(gen, decay=0.9)

    with torch.no_grad():
        for p in gen.parameters():
            p.add_(1.0)
    ema.update(gen)

    for p_gen, p_ema in zip(gen.parameters(), ema.shadow.parameters()):
        assert not torch.allclose(p_gen, p_ema)
    assert ema.num_updates == 1


def test_legacy_dcgan_forward_and_converted_weights() -> None:
    model = LegacyDCGANGenerator(latent_dim=100)
    ckpt_path = Path("models/legacy_dcgan64.pt")
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["generator_state_dict"])
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 100))
    assert out.shape == (2, 3, 64, 64)
    assert torch.isfinite(out).all()
