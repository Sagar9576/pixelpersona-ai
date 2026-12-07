"""PixelPersona v2 Conditional ResNet-GAN with FiLM Conditioning, Self-Attention,
Spectral Normalization, and Projection + Auxiliary Attribute Discrimination.

Designed to eliminate the checkerboard artifacts, vertical distortion, and mode
collapse of vanilla 64x64 DCGANs while supporting both 64x64 and 128x128 synthesis
with fine-grained CelebA facial attribute control.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from pixelpersona.config import ModelConfig


def _maybe_sn(module: nn.Module, enabled: bool) -> nn.Module:
    return spectral_norm(module) if enabled else module


def init_gan_weights(module: nn.Module) -> None:
    """Apply stable GAN weight initialization (Xavier/Normal)."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ConditionalBatchNorm2d(nn.Module):
    """Feature-wise Linear Modulation (FiLM) BatchNorm conditioned on style/attrs."""

    def __init__(self, num_features: int, cond_dim: int) -> None:
        super().__init__()
        self.num_features = num_features
        self.cond_dim = cond_dim
        if cond_dim > 0:
            self.bn = nn.BatchNorm2d(num_features, affine=False)
            self.gamma_fc = nn.Linear(cond_dim, num_features)
            self.beta_fc = nn.Linear(cond_dim, num_features)
            nn.init.zeros_(self.gamma_fc.weight)
            nn.init.zeros_(self.gamma_fc.bias)
            nn.init.zeros_(self.beta_fc.weight)
            nn.init.zeros_(self.beta_fc.bias)
        else:
            self.bn = nn.BatchNorm2d(num_features, affine=True)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        out = self.bn(x)
        if self.cond_dim > 0 and cond is not None:
            gamma = 1.0 + self.gamma_fc(cond).unsqueeze(-1).unsqueeze(-1)
            beta = self.beta_fc(cond).unsqueeze(-1).unsqueeze(-1)
            out = gamma * out + beta
        return out


class SelfAttention2d(nn.Module):
    """Memory-efficient SAGAN/BigGAN self-attention for global facial symmetry."""

    def __init__(self, channels: int, use_sn: bool = True) -> None:
        super().__init__()
        mid = max(channels // 8, 8)
        self.query = _maybe_sn(nn.Conv2d(channels, mid, 1, bias=False), use_sn)
        self.key = _maybe_sn(nn.Conv2d(channels, mid, 1, bias=False), use_sn)
        self.value = _maybe_sn(nn.Conv2d(channels, channels // 2, 1, bias=False), use_sn)
        self.out_proj = _maybe_sn(nn.Conv2d(channels // 2, channels, 1, bias=False), use_sn)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q = self.query(x).view(b, -1, h * w).permute(0, 2, 1)  # (B, HW, C')
        pooled = F.max_pool2d(x, 2) if (h >= 16 and w >= 16) else x
        k = self.key(pooled).view(b, -1, pooled.shape[2] * pooled.shape[3])  # (B, C', HW/4)
        v = self.value(pooled).view(b, -1, pooled.shape[2] * pooled.shape[3])  # (B, C/2, HW/4)

        attn = torch.bmm(q, k) * (q.shape[-1] ** -0.5)
        attn = F.softmax(attn, dim=-1)  # (B, HW, HW/4)

        out = torch.bmm(v, attn.permute(0, 2, 1)).view(b, c // 2, h, w)
        out = self.out_proj(out)
        return x + self.gamma * out


class GenResBlock(nn.Module):
    """Artifact-free residual upsampling block (Bilinear Upsample + 3x3 Conv)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        use_sn: bool = True,
    ) -> None:
        super().__init__()
        self.cbn1 = ConditionalBatchNorm2d(in_channels, cond_dim)
        self.conv1 = _maybe_sn(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1), use_sn
        )
        self.cbn2 = ConditionalBatchNorm2d(out_channels, cond_dim)
        self.conv2 = _maybe_sn(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1), use_sn
        )
        self.skip = _maybe_sn(nn.Conv2d(in_channels, out_channels, kernel_size=1), use_sn)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = F.leaky_relu(self.cbn1(x, cond), 0.2, inplace=False)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.conv1(h)
        h = F.leaky_relu(self.cbn2(h, cond), 0.2, inplace=False)
        h = self.conv2(h)

        s = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        s = self.skip(s)
        return h + s


class ConditionalResGenerator(nn.Module):
    """PixelPersona v2 Conditional ResNet Generator (64x64 or 128x128)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.image_size not in (64, 128):
            raise ValueError(f"image_size must be 64 or 128, got {config.image_size}")

        self.config = config
        self.image_size = config.image_size
        self.latent_dim = config.latent_dim
        self.num_attributes = config.num_attributes
        self.attributes = list(config.attributes)

        num_stages = int(math.log2(self.image_size)) - 2  # 4 for 64x64, 5 for 128x128
        # Channel schedule from 4x4 up to image_size
        ch_schedule = [
            min(config.base_channels * (2 ** (num_stages - 1 - i)), config.max_channels)
            for i in range(num_stages + 1)
        ]
        # e.g. 64x64 (base=64, max=512): [512, 256, 128, 64, 64]
        # e.g. 128x128 (base=64, max=512): [512, 512, 256, 128, 64, 64]
        if self.image_size == 64:
            ch_schedule = [
                min(config.base_channels * 8, config.max_channels),
                min(config.base_channels * 4, config.max_channels),
                min(config.base_channels * 2, config.max_channels),
                config.base_channels,
                config.base_channels,
            ]
        else:
            ch_schedule = [
                min(config.base_channels * 8, config.max_channels),
                min(config.base_channels * 8, config.max_channels),
                min(config.base_channels * 4, config.max_channels),
                min(config.base_channels * 2, config.max_channels),
                config.base_channels,
                config.base_channels,
            ]

        self.init_channels = ch_schedule[0]
        in_dim = config.latent_dim + config.num_attributes
        self.cond_dim = 256

        # Mapping MLP projects [z, attrs] into a disentangled style/conditioning vector
        self.mapping = nn.Sequential(
            nn.Linear(in_dim, self.cond_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(self.cond_dim, self.cond_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.fc_init = _maybe_sn(
            nn.Linear(in_dim, 4 * 4 * self.init_channels), config.use_spectral_norm
        )

        self.blocks = nn.ModuleList()
        self.attentions = nn.ModuleDict()
        cur_res = 4
        for idx in range(num_stages):
            in_c, out_c = ch_schedule[idx], ch_schedule[idx + 1]
            self.blocks.append(
                GenResBlock(in_c, out_c, cond_dim=self.cond_dim, use_sn=config.use_spectral_norm)
            )
            cur_res *= 2
            if config.use_attention and cur_res == config.attention_resolution:
                self.attentions[str(idx)] = SelfAttention2d(out_c, use_sn=config.use_spectral_norm)

        final_ch = ch_schedule[-1]
        self.final_bn = nn.BatchNorm2d(final_ch)
        self.to_rgb = _maybe_sn(
            nn.Conv2d(final_ch, 3, kernel_size=3, padding=1), config.use_spectral_norm
        )

        self.apply(init_gan_weights)
        # Re-zero FiLM layers after global weight init so conditioning starts at identity
        for mod in self.modules():
            if isinstance(mod, ConditionalBatchNorm2d) and mod.cond_dim > 0:
                nn.init.zeros_(mod.gamma_fc.weight)
                nn.init.zeros_(mod.gamma_fc.bias)
                nn.init.zeros_(mod.beta_fc.weight)
                nn.init.zeros_(mod.beta_fc.bias)

    def forward(
        self,
        z: torch.Tensor,
        attrs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.num_attributes > 0:
            if attrs is None:
                attrs = torch.zeros(
                    z.shape[0], self.num_attributes, device=z.device, dtype=z.dtype
                )
            inp = torch.cat([z, attrs], dim=1)
        else:
            inp = z

        cond = self.mapping(inp)
        x = self.fc_init(inp).view(z.shape[0], self.init_channels, 4, 4)

        for idx, block in enumerate(self.blocks):
            x = block(x, cond)
            key = str(idx)
            if key in self.attentions:
                x = self.attentions[key](x)

        x = F.leaky_relu(self.final_bn(x), 0.2, inplace=False)
        return torch.tanh(self.to_rgb(x))


class DiscResBlock(nn.Module):
    """Spectrally normalized residual downsampling block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        downsample: bool = True,
        first_block: bool = False,
        use_sn: bool = True,
    ) -> None:
        super().__init__()
        self.downsample = downsample
        self.first_block = first_block
        self.conv1 = _maybe_sn(nn.Conv2d(in_channels, out_channels, 3, padding=1), use_sn)
        self.conv2 = _maybe_sn(nn.Conv2d(out_channels, out_channels, 3, padding=1), use_sn)
        self.skip = (
            _maybe_sn(nn.Conv2d(in_channels, out_channels, 1), use_sn)
            if (in_channels != out_channels or downsample)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x if self.first_block else F.leaky_relu(x, 0.2, inplace=False)
        h = self.conv1(h)
        h = F.leaky_relu(h, 0.2, inplace=False)
        h = self.conv2(h)
        if self.downsample:
            h = F.avg_pool2d(h, 2)

        s = x
        if self.first_block:
            if self.downsample:
                s = F.avg_pool2d(s, 2)
            s = self.skip(s)
        else:
            s = self.skip(s)
            if self.downsample:
                s = F.avg_pool2d(s, 2)
        return h + s


class ProjectionDiscriminator(nn.Module):
    """Spectrally normalized Projection Discriminator with auxiliary attribute head."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.image_size not in (64, 128):
            raise ValueError(f"image_size must be 64 or 128, got {config.image_size}")

        self.config = config
        self.image_size = config.image_size
        self.num_attributes = config.num_attributes
        use_sn = config.use_spectral_norm

        if self.image_size == 64:
            ch_schedule = [
                3,
                config.base_channels,
                min(config.base_channels * 2, config.max_channels),
                min(config.base_channels * 4, config.max_channels),
                min(config.base_channels * 8, config.max_channels),
            ]
        else:
            ch_schedule = [
                3,
                config.base_channels,
                config.base_channels,
                min(config.base_channels * 2, config.max_channels),
                min(config.base_channels * 4, config.max_channels),
                min(config.base_channels * 8, config.max_channels),
            ]

        self.blocks = nn.ModuleList()
        self.attentions = nn.ModuleDict()
        cur_res = self.image_size
        for idx in range(len(ch_schedule) - 1):
            in_c, out_c = ch_schedule[idx], ch_schedule[idx + 1]
            self.blocks.append(
                DiscResBlock(
                    in_c,
                    out_c,
                    downsample=True,
                    first_block=(idx == 0),
                    use_sn=use_sn,
                )
            )
            cur_res //= 2
            if config.use_attention and cur_res == config.attention_resolution:
                self.attentions[str(idx)] = SelfAttention2d(out_c, use_sn=use_sn)

        final_ch = ch_schedule[-1]
        self.final_block = DiscResBlock(
            final_ch, final_ch, downsample=False, first_block=False, use_sn=use_sn
        )
        self.fc_real = _maybe_sn(nn.Linear(final_ch, 1), use_sn)

        if self.num_attributes > 0:
            # Projection conditioning (Miyato & Koyama, ICLR 2018)
            self.attr_embed = _maybe_sn(nn.Linear(self.num_attributes, final_ch), use_sn)
            # Auxiliary attribute classification head (AC-GAN style)
            self.fc_attrs = _maybe_sn(nn.Linear(final_ch, self.num_attributes), use_sn)
        else:
            self.attr_embed = None
            self.fc_attrs = None

        self.apply(init_gan_weights)

    def forward(
        self,
        x: torch.Tensor,
        attrs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = x
        for idx, block in enumerate(self.blocks):
            h = block(h)
            key = str(idx)
            if key in self.attentions:
                h = self.attentions[key](h)

        h = self.final_block(h)
        h = F.leaky_relu(h, 0.2, inplace=False)
        # Global sum pooling (preserves spatial magnitude better than avg pool in ResGAN)
        h = h.sum(dim=(2, 3))

        realism = self.fc_real(h)
        attr_logits: torch.Tensor | None = None

        if self.num_attributes > 0:
            if attrs is not None and self.attr_embed is not None:
                proj = torch.sum(self.attr_embed(attrs) * h, dim=1, keepdim=True)
                realism = realism + proj
            if self.fc_attrs is not None:
                attr_logits = self.fc_attrs(h)

        return realism, attr_logits
