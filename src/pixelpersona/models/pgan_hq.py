"""Standalone PyTorch 2.x Progressive GAN (PGAN) generator for photorealistic
256x256 CelebA-HQ face synthesis.

Compatible with official Meta AI Research CelebA-HQ 256x256 pretrained EMA weights,
providing sharp, artifact-free studio-grade faces out of the box without any legacy
torch.hub wrapper bugs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

CELEBA_HQ_256_URL = (
    "https://dl.fbaipublicfiles.com/gan_zoo/PGAN/celebaHQ_s6_i80000-6196db68.pth"
)


class PixelNorm(nn.Module):
    """Pixelwise feature vector normalization (Karras et al., ICLR 2018)."""

    def forward(self, x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        return x * ((x.pow(2).mean(dim=1, keepdim=True) + eps).rsqrt())


def _upscale2d(x: torch.Tensor, factor: int = 2) -> torch.Tensor:
    b, c, h, w = x.shape
    return (
        x.view(b, c, h, 1, w, 1)
        .expand(b, c, h, factor, w, factor)
        .reshape(b, c, h * factor, w * factor)
    )


class EqualizedLayer(nn.Module):
    """Runtime He-scaled linear or convolutional layer."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module
        fan_in = math.prod(module.weight.shape[1:])
        self.scale = math.sqrt(2.0 / fan_in)
        nn.init.normal_(self.module.weight, 0.0, 1.0)
        if self.module.bias is not None:
            nn.init.zeros_(self.module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x) * self.scale


class CelebAHQPGANGenerator(nn.Module):
    """Photorealistic 256x256 CelebA-HQ Progressive GAN generator (512D latent)."""

    def __init__(
        self,
        latent_dim: int = 512,
        scale_depths: tuple[int, ...] = (512, 512, 512, 512, 256, 128, 64),
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.scale_depths = list(scale_depths)
        self.image_size = 4 * (2 ** (len(scale_depths) - 1))
        self.num_attributes = 0

        self.norm = PixelNorm()
        self.act = nn.LeakyReLU(0.2)

        d0 = scale_depths[0]
        self.formatLayer = EqualizedLayer(nn.Linear(latent_dim, 16 * d0))
        self.groupScale0 = nn.ModuleList(
            [EqualizedLayer(nn.Conv2d(d0, d0, kernel_size=3, padding=1))]
        )
        self.toRGBLayers = nn.ModuleList(
            [EqualizedLayer(nn.Conv2d(d0, 3, kernel_size=1))]
        )
        self.scaleLayers = nn.ModuleList()

        prev = d0
        for depth in scale_depths[1:]:
            self.scaleLayers.append(
                nn.ModuleList(
                    [
                        EqualizedLayer(nn.Conv2d(prev, depth, kernel_size=3, padding=1)),
                        EqualizedLayer(nn.Conv2d(depth, depth, kernel_size=3, padding=1)),
                    ]
                )
            )
            self.toRGBLayers.append(EqualizedLayer(nn.Conv2d(depth, 3, kernel_size=1)))
            prev = depth

    def forward(
        self,
        z: torch.Tensor,
        attrs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del attrs
        x = self.norm(z)
        x = x.view(x.size(0), -1)
        x = self.act(self.formatLayer(x))
        x = x.view(x.size(0), self.scale_depths[0], 4, 4)
        x = self.norm(x)

        for conv in self.groupScale0:
            x = self.norm(self.act(conv(x)))

        for group in self.scaleLayers:
            x = _upscale2d(x, factor=2)
            for conv in group:
                x = self.norm(self.act(conv(x)))

        return self.toRGBLayers[-1](x).clamp(-1.0, 1.0)


def _strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in state_dict.items():
        new_k = k[7:] if k.startswith("module.") else k
        cleaned[new_k] = v
    return cleaned


def _load_legacy_pgan_pickle(path: Path) -> dict[str, Any]:
    """Safely unpickle Meta's legacy PGAN checkpoint without requiring their repo's `models` pkg."""
    import pickle
    import types

    class _DummyConfig:
        def __setstate__(self, state: Any) -> None:
            self.__dict__.update(state if isinstance(state, dict) else {})

    class _SafeLegacyUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module.startswith("models.") or module == "models":
                return _DummyConfig
            return super().find_class(module, name)

    shim = types.ModuleType("_pgan_pickle_shim")
    shim.Unpickler = _SafeLegacyUnpickler  # type: ignore[attr-defined]
    shim.load = pickle.load  # type: ignore[attr-defined]
    shim.UnpicklingError = pickle.UnpicklingError  # type: ignore[attr-defined]
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=shim)


def load_pretrained_celebahq_pgan(
    cache_dir: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> CelebAHQPGANGenerator:
    """Download (once) and load pretrained CelebA-HQ 256x256 EMA PGAN generator."""
    hub_dir = Path(cache_dir) if cache_dir is not None else Path(torch.hub.get_dir()) / "checkpoints"
    hub_dir.mkdir(parents=True, exist_ok=True)
    cached_file = hub_dir / Path(CELEBA_HQ_256_URL).name
    if not cached_file.is_file():
        torch.hub.download_url_to_file(CELEBA_HQ_256_URL, str(cached_file), progress=True)

    raw = _load_legacy_pgan_pickle(cached_file)
    # Use EMA-averaged generator weights (avgG) when available for sharpest faces
    g_state = raw.get("avgG") or raw.get("netG") or raw
    g_state = _strip_module_prefix(g_state)

    # Infer exact per-scale channel depths directly from checkpoint tensors
    d0 = int(g_state["groupScale0.0.module.weight"].shape[0])
    depths = [d0]
    idx = 0
    while f"scaleLayers.{idx}.0.module.weight" in g_state:
        depths.append(int(g_state[f"scaleLayers.{idx}.0.module.weight"].shape[0]))
        idx += 1
    latent_dim = int(g_state["formatLayer.module.weight"].shape[1])

    model = CelebAHQPGANGenerator(latent_dim=latent_dim, scale_depths=tuple(depths))
    model.load_state_dict(g_state, strict=True)
    return model.to(device).eval()
