"""Configuration schemas and CelebA attribute presets for PixelPersona AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

# 12 high-signal, visually expressive CelebA facial attributes used for
# conditional generation (matches column names in list_attr_celeba.csv).
DEFAULT_ATTRIBUTES: list[str] = [
    "Smiling",
    "Eyeglasses",
    "Male",
    "Young",
    "Blond_Hair",
    "Black_Hair",
    "Brown_Hair",
    "Mustache",
    "Wearing_Hat",
    "Heavy_Makeup",
    "Wavy_Hair",
    "Pale_Skin",
]

ATTRIBUTE_DISPLAY_LABELS: dict[str, str] = {
    "Smiling": "Smiling",
    "Eyeglasses": "Eyeglasses",
    "Male": "Masculine Features",
    "Young": "Youthful",
    "Blond_Hair": "Blonde Hair",
    "Black_Hair": "Black Hair",
    "Brown_Hair": "Brown Hair",
    "Mustache": "Mustache",
    "Wearing_Hat": "Wearing Hat",
    "Heavy_Makeup": "Makeup",
    "Wavy_Hair": "Wavy Hair",
    "Pale_Skin": "Fair Complexion",
}


@dataclass
class ModelConfig:
    """Architecture hyperparameters for PixelPersona v2 Conditional GAN."""

    arch: str = "conditional_resgan_v2"
    image_size: int = 64
    latent_dim: int = 128
    base_channels: int = 64
    max_channels: int = 512
    attributes: list[str] = field(default_factory=lambda: list(DEFAULT_ATTRIBUTES))
    use_attention: bool = True
    attention_resolution: int = 32
    use_spectral_norm: bool = True

    @property
    def num_attributes(self) -> int:
        return len(self.attributes)


@dataclass
class TrainingConfig:
    """Training hyperparameters and stabilization settings."""

    epochs: int = 50
    batch_size: int = 128
    num_workers: int = 2
    lr_g: float = 1e-4
    lr_d: float = 2e-4
    beta1: float = 0.0
    beta2: float = 0.999
    loss_type: str = "hinge"  # "hinge" | "bce"
    n_critic: int = 1
    attr_loss_weight: float = 1.5
    r1_gamma: float = 0.0
    r1_interval: int = 16
    use_diff_augment: bool = True
    use_ema: bool = True
    ema_decay: float = 0.999
    use_amp: bool = True
    grad_clip_norm: float = 5.0
    celeba_crop_size: int = 148
    seed: int = 42
    sample_interval: int = 1
    checkpoint_interval: int = 5
    eval_fid_interval: int = 5
    fid_num_samples: int = 1024
    output_dir: str = "outputs/run_v2"


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    name: str = "pixelpersona_v2_64"
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        with Path(path).open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        model_cfg = ModelConfig(**raw.get("model", {}))
        train_cfg = TrainingConfig(**raw.get("training", {}))
        return cls(
            name=raw.get("name", "pixelpersona_v2"),
            model=model_cfg,
            training=train_cfg,
        )
