"""Unified inference engine supporting Studio HD 256x256 PGAN, PixelPersona v2
Conditional ResGAN, and Legacy v1 DCGAN checkpoints.
"""

from __future__ import annotations

import io
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter

from pixelpersona.config import ModelConfig
from pixelpersona.inference.latent import latent_arithmetic, sample_latent, slerp_sequence
from pixelpersona.inference.persona_studio import restore_gan_face
from pixelpersona.models.conditional_gan import ConditionalResGenerator
from pixelpersona.models.legacy_dcgan import LegacyDCGANGenerator, convert_keras_generator
from pixelpersona.models.pgan_hq import load_pretrained_celebahq_pgan


@dataclass
class SynthesisResult:
    """Container for generated images and synthesis metadata."""

    images: list[Image.Image]
    latency_ms: float
    seed: int | None
    arch: str
    resolution: int


def discover_checkpoints(root: str | Path = ".") -> list[Path]:
    """Find available PixelPersona generator checkpoints (.pt and .keras)."""
    root = Path(root)
    found: list[Path] = []
    search_dirs = [root / "models", root / "outputs", root]
    seen: set[Path] = set()

    for base in search_dirs:
        if not base.exists():
            continue
        patterns = ["*.pt", "*.keras"] if base == root else ["**/*.pt", "**/*.keras"]
        for pat in patterns:
            for path in sorted(base.glob(pat)):
                resolved = path.resolve()
                if "checkpoint_epoch_" in path.name:
                    continue
                if resolved not in seen and path.is_file():
                    seen.add(resolved)
                    found.append(path)

    def _priority(p: Path) -> tuple[int, str]:
        name = p.name.lower()
        if "v2" in name and p.suffix == ".pt":
            return (0, name)
        if p.suffix == ".pt":
            return (1, name)
        return (2, name)

    found.sort(key=_priority)
    return found


def tensor_to_pil_list(
    tensors: torch.Tensor,
    upscale: int = 1,
    sharpen: bool = False,
    suppress_artifacts: bool = False,
) -> list[Image.Image]:
    """Convert [-1, 1] NCHW batch tensor into crisp RGB PIL Images."""
    arr = ((tensors.detach().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte()
    arr_np = arr.permute(0, 2, 3, 1).cpu().numpy()

    results: list[Image.Image] = []
    for img_arr in arr_np:
        pil = Image.fromarray(img_arr, mode="RGB")
        if upscale > 1:
            new_size = (pil.width * upscale, pil.height * upscale)
            pil = pil.resize(new_size, Image.Resampling.LANCZOS)
        if suppress_artifacts:
            pil = restore_gan_face(pil, suppress_chroma_artifacts=True)
        elif sharpen:
            pil = pil.filter(ImageFilter.UnsharpMask(radius=1.1, percent=95, threshold=2))
        results.append(pil)
    return results


def images_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def images_to_gif_bytes(
    frames: list[Image.Image],
    fps: int = 8,
    boomerang: bool = True,
) -> bytes:
    """Encode a list of PIL frames into a smooth looping animated GIF."""
    if not frames:
        raise ValueError("frames cannot be empty")
    seq = list(frames)
    if boomerang and len(frames) > 2:
        seq = seq + list(reversed(frames[1:-1]))
    duration_ms = max(25, int(1000 / max(1, fps)))
    buf = io.BytesIO()
    seq[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=seq[1:],
        duration=duration_ms,
        loop=0,
    )
    return buf.getvalue()


def images_to_grid(images: list[Image.Image], cols: int = 4, padding: int = 4) -> Image.Image:
    """Assemble PIL images into a dark-framed contact sheet."""
    if not images:
        raise ValueError("images cannot be empty")
    w, h = images[0].size
    cols = max(1, min(cols, len(images)))
    rows = int(np.ceil(len(images) / cols))
    canvas = Image.new(
        "RGB",
        (cols * w + (cols + 1) * padding, rows * h + (rows + 1) * padding),
        color=(15, 23, 42),
    )
    for idx, img in enumerate(images):
        r, c = divmod(idx, cols)
        resized = img if img.size == (w, h) else img.resize((w, h), Image.Resampling.LANCZOS)
        canvas.paste(resized, (padding + c * (w + padding), padding + r * (h + padding)))
    return canvas


def images_to_zip_bytes(
    images: list[Image.Image] | dict[str, Image.Image],
    prefix: str = "persona",
) -> bytes:
    """Pack generated faces (list or named style dict) into a downloadable ZIP."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if isinstance(images, dict):
            for name, img in images.items():
                slug = name.lower().replace(" ", "_").replace("/", "_")
                zf.writestr(f"{slug}.png", images_to_png_bytes(img))
        else:
            for i, img in enumerate(images, start=1):
                zf.writestr(f"{prefix}_{i:02d}.png", images_to_png_bytes(img))
    return buf.getvalue()


class FaceSynthesizer:
    """High-level inference interface for PixelPersona AI Studio & CLI."""

    def __init__(
        self,
        generator: nn.Module,
        arch: str,
        image_size: int,
        latent_dim: int,
        attributes: list[str],
        device: torch.device | str = "cpu",
        checkpoint_path: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.generator = generator.to(self.device).eval()
        self.arch = arch
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.attributes = list(attributes)
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path else None
        self.metadata = metadata or {}

    @property
    def supports_attributes(self) -> bool:
        return len(self.attributes) > 0

    @classmethod
    def from_pretrained_hd(
        cls,
        cache_dir: str | Path | None = None,
        device: str | torch.device | None = None,
    ) -> FaceSynthesizer:
        """Load the photorealistic 256x256 CelebA-HQ Progressive GAN (Studio HD)."""
        resolved_device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        gen = load_pretrained_celebahq_pgan(cache_dir=cache_dir, device=resolved_device)
        return cls(
            generator=gen,
            arch="pgan_celebahq_256",
            image_size=gen.image_size,
            latent_dim=gen.latent_dim,
            attributes=[],
            device=resolved_device,
            checkpoint_path="pretrained:celebahq-pgan-256",
            metadata={"version": "2.0-HD", "dataset": "CelebA-HQ 256×256"},
        )

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device | None = None,
    ) -> FaceSynthesizer:
        """Load either a PixelPersona v2 `.pt`, legacy v1 `.pt`, or raw `.keras` file."""
        path = Path(path)
        resolved_device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        if path.suffix.lower() == ".keras":
            gen = convert_keras_generator(path)
            return cls(
                generator=gen,
                arch="legacy_dcgan_v1",
                image_size=64,
                latent_dim=100,
                attributes=[],
                device=resolved_device,
                checkpoint_path=path,
                metadata={"version": "1.0.0", "source": path.name},
            )

        payload = torch.load(path, map_location=resolved_device, weights_only=False)
        arch = payload.get("arch", "legacy_dcgan_v1")

        if arch == "legacy_dcgan_v1":
            latent_dim = int(payload.get("latent_dim", 100))
            gen = LegacyDCGANGenerator(latent_dim=latent_dim)
            gen.load_state_dict(payload["generator_state_dict"])
            return cls(
                generator=gen,
                arch=arch,
                image_size=int(payload.get("image_size", 64)),
                latent_dim=latent_dim,
                attributes=[],
                device=resolved_device,
                checkpoint_path=path,
                metadata={k: v for k, v in payload.items() if "state_dict" not in k},
            )

        model_cfg_dict = payload.get("model_config") or payload.get("config", {}).get("model", {})
        model_cfg = ModelConfig(**model_cfg_dict)
        gen = ConditionalResGenerator(model_cfg)
        state = (
            payload["ema_state_dict"]["shadow"]
            if payload.get("ema_state_dict") and "shadow" in payload["ema_state_dict"]
            else payload["generator_state_dict"]
        )
        gen.load_state_dict(state)
        return cls(
            generator=gen,
            arch=model_cfg.arch,
            image_size=model_cfg.image_size,
            latent_dim=model_cfg.latent_dim,
            attributes=list(model_cfg.attributes),
            device=resolved_device,
            checkpoint_path=path,
            metadata={k: v for k, v in payload.items() if "state_dict" not in k},
        )

    def model_info(self) -> dict[str, Any]:
        num_params = sum(p.numel() for p in self.generator.parameters())
        return {
            "arch": self.arch,
            "image_size": self.image_size,
            "latent_dim": self.latent_dim,
            "num_attributes": len(self.attributes),
            "attributes": list(self.attributes),
            "num_parameters": num_params,
            "device": str(self.device),
            "checkpoint": self.checkpoint_path,
            "best_fid": self.metadata.get("best_fid"),
        }

    def sample_latent(
        self,
        batch: int = 1,
        seed: int | None = None,
        truncation: float = 0.80,
    ) -> torch.Tensor:
        return sample_latent(
            batch=batch,
            latent_dim=self.latent_dim,
            seed=seed,
            truncation=truncation,
            device=self.device,
        )

    def build_attr_tensor(
        self,
        attr_values: dict[str, float] | None,
        batch: int = 1,
    ) -> torch.Tensor | None:
        if not self.supports_attributes:
            return None
        values = attr_values or {}
        vec = [float(np.clip(values.get(name, 0.0), -1.0, 1.0)) for name in self.attributes]
        return torch.tensor([vec], dtype=torch.float32, device=self.device).repeat(batch, 1)

    @torch.no_grad()
    def generate_tensors(
        self,
        z: torch.Tensor,
        attrs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.generator(
            z.to(self.device), attrs.to(self.device) if attrs is not None else None
        )

    def _should_suppress_artifacts(self) -> bool:
        return self.arch == "legacy_dcgan_v1"

    def generate_single(
        self,
        seed: int | None = 42,
        truncation: float = 0.80,
        latent_overrides: dict[int, float] | None = None,
        attr_values: dict[str, float] | None = None,
        upscale: int = 1,
        sharpen: bool = False,
    ) -> SynthesisResult:
        """Synthesize a single face with seed-locked latent overrides and optional attributes."""
        t0 = time.perf_counter()
        z = self.sample_latent(batch=1, seed=seed, truncation=truncation)
        if latent_overrides:
            for dim_idx, val in latent_overrides.items():
                if 0 <= dim_idx < self.latent_dim:
                    z[0, dim_idx] = float(val)
        attrs = self.build_attr_tensor(attr_values, batch=1)
        out = self.generate_tensors(z, attrs)
        imgs = tensor_to_pil_list(
            out,
            upscale=upscale,
            sharpen=sharpen,
            suppress_artifacts=self._should_suppress_artifacts(),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SynthesisResult(
            images=imgs,
            latency_ms=latency_ms,
            seed=seed,
            arch=self.arch,
            resolution=self.image_size * upscale,
        )

    def generate_batch(
        self,
        count: int = 4,
        seed: int | None = None,
        truncation: float = 0.80,
        attr_values: dict[str, float] | None = None,
        upscale: int = 1,
        sharpen: bool = False,
    ) -> SynthesisResult:
        """Generate a batch of faces in a single forward pass."""
        t0 = time.perf_counter()
        z = self.sample_latent(batch=count, seed=seed, truncation=truncation)
        attrs = self.build_attr_tensor(attr_values, batch=count)
        out = self.generate_tensors(z, attrs)
        imgs = tensor_to_pil_list(
            out,
            upscale=upscale,
            sharpen=sharpen,
            suppress_artifacts=self._should_suppress_artifacts(),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SynthesisResult(
            images=imgs,
            latency_ms=latency_ms,
            seed=seed,
            arch=self.arch,
            resolution=self.image_size * upscale,
        )

    def morph(
        self,
        seed_start: int,
        seed_end: int,
        steps: int = 8,
        method: str = "slerp",
        truncation: float = 0.80,
        attrs_start: dict[str, float] | None = None,
        attrs_end: dict[str, float] | None = None,
        upscale: int = 1,
        sharpen: bool = False,
    ) -> tuple[SynthesisResult, list[float]]:
        """Smoothly morph between two seeds using SLERP (or LERP) in latent space."""
        t0 = time.perf_counter()
        z0 = self.sample_latent(batch=1, seed=seed_start, truncation=truncation)
        z1 = self.sample_latent(batch=1, seed=seed_end, truncation=truncation)
        z_seq, alphas = slerp_sequence(z0, z1, steps=steps, method=method)

        attrs_seq: torch.Tensor | None = None
        if self.supports_attributes:
            a0 = self.build_attr_tensor(attrs_start, batch=1)
            a1 = self.build_attr_tensor(
                attrs_end if attrs_end is not None else attrs_start, batch=1
            )
            assert a0 is not None and a1 is not None
            attrs_seq = torch.cat([(1.0 - a) * a0 + a * a1 for a in alphas], dim=0)

        out = self.generate_tensors(z_seq, attrs_seq)
        imgs = tensor_to_pil_list(
            out,
            upscale=upscale,
            sharpen=sharpen,
            suppress_artifacts=self._should_suppress_artifacts(),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return (
            SynthesisResult(
                images=imgs,
                latency_ms=latency_ms,
                seed=seed_start,
                arch=self.arch,
                resolution=self.image_size * upscale,
            ),
            alphas,
        )

    def arithmetic(
        self,
        seed_a: int,
        seed_b: int,
        seed_c: int,
        weight_b: float = 1.0,
        weight_c: float = 1.0,
        truncation: float = 0.80,
        upscale: int = 1,
        sharpen: bool = False,
    ) -> dict[str, Image.Image]:
        """Compute visual latent arithmetic: Face A - wB * Face B + wC * Face C."""
        z_a = self.sample_latent(batch=1, seed=seed_a, truncation=truncation)
        z_b = self.sample_latent(batch=1, seed=seed_b, truncation=truncation)
        z_c = self.sample_latent(batch=1, seed=seed_c, truncation=truncation)
        z_res = latent_arithmetic(z_a, z_b, z_c, weight_b=weight_b, weight_c=weight_c)

        z_all = torch.cat([z_a, z_b, z_c, z_res], dim=0)
        attrs = self.build_attr_tensor(None, batch=4)
        out = self.generate_tensors(z_all, attrs)
        imgs = tensor_to_pil_list(
            out,
            upscale=upscale,
            sharpen=sharpen,
            suppress_artifacts=self._should_suppress_artifacts(),
        )
        return {"a": imgs[0], "b": imgs[1], "c": imgs[2], "result": imgs[3]}
