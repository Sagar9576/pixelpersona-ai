"""Exact PyTorch replica of the legacy PixelPersona v1 Keras DCGAN generator.

Allows lossless loading and fast CPU/GPU inference of the original
``generator_model_final.keras`` weights without requiring TensorFlow at runtime.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _TFConv2DTransposeSame(nn.Module):
    """Matches TensorFlow/Keras Conv2DTranspose(padding='same') exact alignment."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.weight = nn.Parameter(
            torch.empty(in_channels, out_channels, kernel_size, kernel_size)
        )
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            pad = self.kernel_size // 2
            return F.conv_transpose2d(x, self.weight, stride=1, padding=pad)
        # TF Conv2DTranspose(padding='same', stride=2, kernel=5) expands
        # H -> 2*H by computing full transpose (size 2*H + 3) and cropping
        # [top=1, bottom=2] (exact gradient of Conv2D SAME padding).
        out = F.conv_transpose2d(x, self.weight, stride=self.stride, padding=0)
        pad_total = self.kernel_size - self.stride
        pad_top = pad_total // 2
        pad_bottom = pad_total - pad_top
        return out[:, :, pad_top : out.shape[2] - pad_bottom, pad_top : out.shape[3] - pad_bottom]


class LegacyDCGANGenerator(nn.Module):
    """PyTorch mirror of the original 64x64 Keras DCGAN generator (v1)."""

    def __init__(self, latent_dim: int = 100) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.image_size = 64
        self.num_attributes = 0

        self.dense = nn.Linear(latent_dim, 8 * 8 * 256, bias=False)
        self.bn0 = nn.BatchNorm1d(8 * 8 * 256, eps=1e-3, momentum=0.01)

        self.deconv1 = _TFConv2DTransposeSame(256, 128, kernel_size=5, stride=2)
        self.bn1 = nn.BatchNorm2d(128, eps=1e-3, momentum=0.01)

        self.deconv2 = _TFConv2DTransposeSame(128, 64, kernel_size=5, stride=2)
        self.bn2 = nn.BatchNorm2d(64, eps=1e-3, momentum=0.01)

        self.deconv3 = _TFConv2DTransposeSame(64, 32, kernel_size=5, stride=2)
        self.bn3 = nn.BatchNorm2d(32, eps=1e-3, momentum=0.01)

        self.deconv4 = _TFConv2DTransposeSame(32, 3, kernel_size=5, stride=1)

    def forward(
        self,
        z: torch.Tensor,
        attrs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del attrs  # Unconditional v1 generator
        x = self.dense(z)
        x = self.bn0(x)
        x = F.leaky_relu(x, negative_slope=0.3)
        # Keras reshapes (B, 16384) -> (B, 8, 8, 256) NHWC; permute to NCHW
        x = x.view(z.shape[0], 8, 8, 256).permute(0, 3, 1, 2).contiguous()

        x = F.leaky_relu(self.bn1(self.deconv1(x)), negative_slope=0.3)
        x = F.leaky_relu(self.bn2(self.deconv2(x)), negative_slope=0.3)
        x = F.leaky_relu(self.bn3(self.deconv3(x)), negative_slope=0.3)
        x = torch.tanh(self.deconv4(x))
        return x


def _load_bn(bn: nn.BatchNorm1d | nn.BatchNorm2d, group: Any) -> None:
    bn.weight.data.copy_(torch.from_numpy(np.asarray(group["vars/0"], dtype=np.float32)))
    bn.bias.data.copy_(torch.from_numpy(np.asarray(group["vars/1"], dtype=np.float32)))
    bn.running_mean.data.copy_(torch.from_numpy(np.asarray(group["vars/2"], dtype=np.float32)))
    bn.running_var.data.copy_(torch.from_numpy(np.asarray(group["vars/3"], dtype=np.float32)))


def convert_keras_generator(
    keras_path: str | Path,
    output_pt_path: str | Path | None = None,
) -> LegacyDCGANGenerator:
    """Convert a Keras 3 ``.keras`` archive of the v1 generator to PyTorch."""
    import h5py

    keras_path = Path(keras_path)
    if not keras_path.exists():
        raise FileNotFoundError(f"Keras model file not found: {keras_path}")

    model = LegacyDCGANGenerator(latent_dim=100)

    with zipfile.ZipFile(keras_path, "r") as archive:
        h5_bytes = archive.read("model.weights.h5")

    with h5py.File(io.BytesIO(h5_bytes), "r") as h5f:
        layers = h5f["layers"]

        # Dense: Keras (in, out) -> PyTorch (out, in)
        dense_w = np.asarray(layers["dense"]["vars/0"], dtype=np.float32)
        model.dense.weight.data.copy_(torch.from_numpy(dense_w.T.copy()))
        _load_bn(model.bn0, layers["batch_normalization"])

        # Conv2DTranspose: Keras (KH, KW, C_out, C_in) -> PyTorch (C_in, C_out, KH, KW)
        mapping = [
            ("conv2d_transpose", model.deconv1, "batch_normalization_1", model.bn1),
            ("conv2d_transpose_1", model.deconv2, "batch_normalization_2", model.bn2),
            ("conv2d_transpose_2", model.deconv3, "batch_normalization_3", model.bn3),
        ]
        for conv_name, conv_mod, bn_name, bn_mod in mapping:
            w = np.asarray(layers[conv_name]["vars/0"], dtype=np.float32)
            conv_mod.weight.data.copy_(torch.from_numpy(np.transpose(w, (3, 2, 0, 1)).copy()))
            _load_bn(bn_mod, layers[bn_name])

        w_final = np.asarray(layers["conv2d_transpose_3"]["vars/0"], dtype=np.float32)
        model.deconv4.weight.data.copy_(
            torch.from_numpy(np.transpose(w_final, (3, 2, 0, 1)).copy())
        )

    model.eval()

    if output_pt_path is not None:
        out = Path(output_pt_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": "legacy_dcgan_v1",
            "version": "1.0.0",
            "image_size": 64,
            "latent_dim": 100,
            "attributes": [],
            "source_file": keras_path.name,
            "generator_state_dict": model.state_dict(),
        }
        torch.save(payload, out)

    return model
