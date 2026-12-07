"""GAN loss functions: Hinge loss, label-smoothed BCE, auxiliary attribute loss, and R1 penalty."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def discriminator_loss(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
    loss_type: str = "hinge",
    real_label_smooth: float = 0.9,
) -> torch.Tensor:
    """Compute adversarial discriminator loss."""
    if loss_type == "hinge":
        loss_real = F.relu(1.0 - real_logits).mean()
        loss_fake = F.relu(1.0 + fake_logits).mean()
        return loss_real + loss_fake
    if loss_type == "bce":
        real_targets = torch.full_like(real_logits, real_label_smooth)
        fake_targets = torch.zeros_like(fake_logits)
        return F.binary_cross_entropy_with_logits(
            real_logits, real_targets
        ) + F.binary_cross_entropy_with_logits(fake_logits, fake_targets)
    raise ValueError(f"Unsupported loss_type: {loss_type!r}")


def generator_loss(
    fake_logits: torch.Tensor,
    loss_type: str = "hinge",
) -> torch.Tensor:
    """Compute adversarial generator loss."""
    if loss_type == "hinge":
        return -fake_logits.mean()
    if loss_type == "bce":
        return F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))
    raise ValueError(f"Unsupported loss_type: {loss_type!r}")


def attribute_loss(
    attr_logits: torch.Tensor | None,
    target_attrs: torch.Tensor | None,
) -> torch.Tensor:
    """Multi-label BCE loss converting {-1, +1} attribute targets into {0, 1}."""
    if attr_logits is None or target_attrs is None or target_attrs.shape[1] == 0:
        device = attr_logits.device if attr_logits is not None else "cpu"
        return torch.tensor(0.0, device=device)
    targets_01 = ((target_attrs + 1.0) * 0.5).clamp(0.0, 1.0)
    return F.binary_cross_entropy_with_logits(attr_logits, targets_01)


def r1_gradient_penalty(
    real_logits: torch.Tensor,
    real_images: torch.Tensor,
) -> torch.Tensor:
    """Zero-centered R1 gradient penalty (Mescheder et al., ICML 2018)."""
    grads = torch.autograd.grad(
        outputs=real_logits.sum(),
        inputs=real_images,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    return grads.pow(2).reshape(grads.shape[0], -1).sum(dim=1).mean()
