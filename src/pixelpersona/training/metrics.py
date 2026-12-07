"""Quantitative GAN evaluation metrics: Fréchet Distance (FID) & training history tracker."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg


def compute_frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Fréchet Distance between two multivariate Gaussians."""
    mu1 = np.atleast_1d(mu1).astype(np.float64)
    mu2 = np.atleast_1d(mu2).astype(np.float64)
    sigma1 = np.atleast_2d(sigma1).astype(np.float64)
    sigma2 = np.atleast_2d(sigma2).astype(np.float64)

    diff = mu1 - mu2
    offset = np.eye(sigma1.shape[0], dtype=np.float64) * eps
    covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if not np.isfinite(covmean).all():
        covmean = linalg.sqrtm((sigma1 + offset * 100.0) @ (sigma2 + offset * 100.0))

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))
    return max(0.0, fid)


class _LightweightFeatureExtractor(nn.Module):
    """Deterministic fallback feature extractor when InceptionV3 weights are offline."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        # Fixed seed so fallback features remain comparable across epochs
        gen = torch.Generator().manual_seed(12345)
        for p in self.parameters():
            nn.init.normal_(p, 0.0, 0.05, generator=gen)
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FIDCalculator:
    """Computes Inception-V3 Fréchet Inception Distance (FID) in pure PyTorch."""

    def __init__(self, device: torch.device | str = "cpu", allow_download: bool = True) -> None:
        self.device = torch.device(device)
        self.backend = "inception_v3"
        self.extractor = self._build_extractor(allow_download=allow_download).to(self.device).eval()

    def _build_extractor(self, allow_download: bool) -> nn.Module:
        if allow_download:
            try:
                from torchvision.models import Inception_V3_Weights, inception_v3

                model = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False)
                model.fc = nn.Identity()
                model.aux_logits = False
                return model
            except Exception:
                pass
        self.backend = "lightweight_fallback"
        return _LightweightFeatureExtractor()

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor, batch_size: int = 64) -> np.ndarray:
        """Extract feature vectors from images normalized in [-1, 1]."""
        feats: list[np.ndarray] = []
        for start in range(0, images.shape[0], batch_size):
            batch = images[start : start + batch_size].to(self.device)
            if self.backend == "inception_v3":
                batch = F.interpolate(batch, size=(299, 299), mode="bilinear", align_corners=False)
            out = self.extractor(batch)
            feats.append(out.cpu().numpy())
        return np.concatenate(feats, axis=0)

    def compute(self, real_images: torch.Tensor, fake_images: torch.Tensor) -> float:
        """Compute FID between two batches of [-1, 1] RGB tensors."""
        real_f = self.extract_features(real_images)
        fake_f = self.extract_features(fake_images)
        mu1, sigma1 = real_f.mean(axis=0), np.cov(real_f, rowvar=False)
        mu2, sigma2 = fake_f.mean(axis=0), np.cov(fake_f, rowvar=False)
        return compute_frechet_distance(mu1, sigma1, mu2, sigma2)


@dataclass
class EpochMetrics:
    epoch: int
    g_loss: float
    d_loss: float
    attr_loss: float
    d_real_mean: float
    d_fake_mean: float
    epoch_seconds: float
    fid: float | None = None


class TrainingHistory:
    """Stores per-epoch GAN training metrics and persists to JSON."""

    def __init__(self, records: list[EpochMetrics] | None = None) -> None:
        self.records: list[EpochMetrics] = records or []

    def append(self, metric: EpochMetrics) -> None:
        self.records.append(metric)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump([asdict(r) for r in self.records], fh, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> TrainingHistory:
        with Path(path).open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls([EpochMetrics(**item) for item in raw])
