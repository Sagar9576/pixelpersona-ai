"""Exponential Moving Average (EMA) wrapper for stable, sharper GAN generation."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class ModelEMA:
    """Maintains an exponential moving average shadow copy of generator weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.num_updates = 0
        self.shadow: nn.Module = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        # Warm-up ramp prevents early noisy weights from dominating EMA
        effective_decay = min(
            self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates)
        )
        model_params = dict(model.named_parameters())
        for name, shadow_p in self.shadow.named_parameters():
            shadow_p.mul_(effective_decay).add_(model_params[name].detach(), alpha=1.0 - effective_decay)

        model_buffers = dict(model.named_buffers())
        for name, shadow_b in self.shadow.named_buffers():
            shadow_b.copy_(model_buffers[name].detach())

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": self.shadow.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        self.shadow.load_state_dict(state["shadow"])
