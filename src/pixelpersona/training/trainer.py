"""Production GAN Trainer with AMP mixed precision, TTUR Adam, EMA, DiffAugment,
FID evaluation, checkpoint resumption, and sample grid logging.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from pixelpersona.config import ExperimentConfig
from pixelpersona.models.conditional_gan import ConditionalResGenerator, ProjectionDiscriminator
from pixelpersona.models.ema import ModelEMA
from pixelpersona.training.augment import diff_augment
from pixelpersona.training.losses import (
    attribute_loss,
    discriminator_loss,
    generator_loss,
    r1_gradient_penalty,
)
from pixelpersona.training.metrics import EpochMetrics, FIDCalculator, TrainingHistory


class GANTrainer:
    """Manages end-to-end training, checkpointing, and evaluation for PixelPersona v2."""

    def __init__(
        self,
        config: ExperimentConfig,
        device: str | torch.device | None = None,
        allow_fid_download: bool = True,
    ) -> None:
        self.config = config
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.use_amp = bool(config.training.use_amp and self.device.type == "cuda")
        self.allow_fid_download = allow_fid_download

        self._seed_everything(config.training.seed)

        self.generator = ConditionalResGenerator(config.model).to(self.device)
        self.discriminator = ProjectionDiscriminator(config.model).to(self.device)
        self.ema = (
            ModelEMA(self.generator, decay=config.training.ema_decay)
            if config.training.use_ema
            else None
        )

        self.opt_g = torch.optim.Adam(
            self.generator.parameters(),
            lr=config.training.lr_g,
            betas=(config.training.beta1, config.training.beta2),
        )
        self.opt_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=config.training.lr_d,
            betas=(config.training.beta1, config.training.beta2),
        )
        self.scaler_g = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.scaler_d = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.output_dir = Path(config.training.output_dir)
        self.samples_dir = self.output_dir / "samples"
        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        self.history = TrainingHistory()
        self.start_epoch = 1
        self.global_step = 0
        self.best_fid: float = float("inf")
        self._fid_calc: FIDCalculator | None = None

        # Fixed visualization seed (16 faces) for epoch-to-epoch progress grids
        self.fixed_z = torch.randn(16, config.model.latent_dim, device=self.device)
        self.fixed_attrs = self._build_showcase_attributes(16).to(self.device)

    @staticmethod
    def _seed_everything(seed: int) -> None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _build_showcase_attributes(self, count: int) -> torch.Tensor:
        k = self.config.model.num_attributes
        if k == 0:
            return torch.zeros(count, 0)
        attrs = torch.full((count, k), -1.0)
        for i in range(count):
            # Activate 2-3 varied attributes per sample so grids showcase diversity
            attrs[i, i % k] = 1.0
            attrs[i, (i * 3 + 1) % k] = 1.0
        return attrs

    def _get_fid_calculator(self) -> FIDCalculator:
        if self._fid_calc is None:
            self._fid_calc = FIDCalculator(
                device=self.device, allow_download=self.allow_fid_download
            )
        return self._fid_calc

    def train_step(
        self,
        real_images: torch.Tensor,
        real_attrs: torch.Tensor,
    ) -> dict[str, float]:
        """Run one discriminator + generator optimization step."""
        cfg = self.config.training
        b = real_images.size(0)
        real_images = real_images.to(self.device, non_blocking=True)
        real_attrs = real_attrs.to(self.device, non_blocking=True)
        use_attrs = self.config.model.num_attributes > 0 and real_attrs.shape[1] > 0

        # -------------------------
        # 1. Discriminator Update
        # -------------------------
        self.opt_d.zero_grad(set_to_none=True)
        z = torch.randn(b, self.config.model.latent_dim, device=self.device)
        cond_attrs = real_attrs if use_attrs else None

        with torch.amp.autocast("cuda", enabled=self.use_amp):
            with torch.no_grad():
                fake_images = self.generator(z, cond_attrs)

            real_in = diff_augment(real_images) if cfg.use_diff_augment else real_images
            fake_in = diff_augment(fake_images) if cfg.use_diff_augment else fake_images

            real_logits, real_attr_logits = self.discriminator(real_in, cond_attrs)
            fake_logits, _ = self.discriminator(fake_in, cond_attrs)

            d_adv = discriminator_loss(real_logits, fake_logits, loss_type=cfg.loss_type)
            d_attr = (
                attribute_loss(real_attr_logits, cond_attrs)
                if use_attrs
                else torch.tensor(0.0, device=self.device)
            )
            d_total = d_adv + cfg.attr_loss_weight * d_attr

        self.scaler_d.scale(d_total).backward()

        # Lazy R1 gradient penalty (optional, computed in FP32 for stability)
        if cfg.r1_gamma > 0.0 and self.global_step % max(1, cfg.r1_interval) == 0:
            real_r1 = real_images.detach().requires_grad_(True)
            r1_logits, _ = self.discriminator(real_r1, cond_attrs)
            r1 = r1_gradient_penalty(r1_logits, real_r1)
            r1_loss = (0.5 * cfg.r1_gamma * cfg.r1_interval) * r1
            self.scaler_d.scale(r1_loss).backward()

        if cfg.grad_clip_norm > 0:
            self.scaler_d.unscale_(self.opt_d)
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), cfg.grad_clip_norm)

        self.scaler_d.step(self.opt_d)
        self.scaler_d.update()

        # -------------------------
        # 2. Generator Update
        # -------------------------
        g_loss_val = 0.0
        g_attr_val = 0.0
        if self.global_step % max(1, cfg.n_critic) == 0:
            self.opt_g.zero_grad(set_to_none=True)
            z_g = torch.randn(b, self.config.model.latent_dim, device=self.device)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                gen_images = self.generator(z_g, cond_attrs)
                gen_in = diff_augment(gen_images) if cfg.use_diff_augment else gen_images
                gen_logits, gen_attr_logits = self.discriminator(gen_in, cond_attrs)

                g_adv = generator_loss(gen_logits, loss_type=cfg.loss_type)
                g_attr = (
                    attribute_loss(gen_attr_logits, cond_attrs)
                    if use_attrs
                    else torch.tensor(0.0, device=self.device)
                )
                g_total = g_adv + cfg.attr_loss_weight * g_attr

            self.scaler_g.scale(g_total).backward()
            if cfg.grad_clip_norm > 0:
                self.scaler_g.unscale_(self.opt_g)
                nn.utils.clip_grad_norm_(self.generator.parameters(), cfg.grad_clip_norm)
            self.scaler_g.step(self.opt_g)
            self.scaler_g.update()

            if self.ema is not None:
                self.ema.update(self.generator)

            g_loss_val = float(g_adv.detach().item())
            g_attr_val = float(g_attr.detach().item())

        self.global_step += 1
        return {
            "g_loss": g_loss_val,
            "d_loss": float(d_adv.detach().item()),
            "attr_loss": float(d_attr.detach().item() if g_attr_val == 0.0 else g_attr_val),
            "d_real": float(real_logits.detach().mean().item()),
            "d_fake": float(fake_logits.detach().mean().item()),
        }

    @torch.no_grad()
    def save_sample_grid(self, epoch: int) -> Path:
        """Render and save a 4x4 progress grid using EMA (or live) generator."""
        model = self.ema.shadow if self.ema is not None else self.generator
        was_training = model.training
        model.eval()
        attrs = self.fixed_attrs if self.config.model.num_attributes > 0 else None
        images = model(self.fixed_z, attrs).clamp(-1.0, 1.0)
        if was_training:
            model.train()

        out_path = self.samples_dir / f"epoch_{epoch:04d}.png"
        save_image((images + 1.0) * 0.5, out_path, nrow=4, padding=2)
        return out_path

    @torch.no_grad()
    def evaluate_fid(self, dataloader: DataLoader, num_samples: int = 512) -> float:
        """Evaluate FID between real dataloader images and generated EMA faces."""
        model = self.ema.shadow if self.ema is not None else self.generator
        model.eval()
        real_chunks: list[torch.Tensor] = []
        fake_chunks: list[torch.Tensor] = []
        collected = 0

        for real_imgs, real_attrs in dataloader:
            real_chunks.append(real_imgs)
            b = real_imgs.size(0)
            z = torch.randn(b, self.config.model.latent_dim, device=self.device)
            attrs = (
                real_attrs.to(self.device)
                if self.config.model.num_attributes > 0 and real_attrs.shape[1] > 0
                else None
            )
            fake_chunks.append(model(z, attrs).clamp(-1.0, 1.0).cpu())
            collected += b
            if collected >= num_samples:
                break

        real_all = torch.cat(real_chunks, dim=0)[:num_samples]
        fake_all = torch.cat(fake_chunks, dim=0)[:num_samples]
        return self._get_fid_calculator().compute(real_all, fake_all)

    def save_checkpoint(self, epoch: int, filename: str | None = None) -> Path:
        """Save full training state for resumption."""
        ckpt_path = self.checkpoints_dir / (filename or f"checkpoint_epoch_{epoch:04d}.pt")
        payload = {
            "epoch": epoch,
            "global_step": self.global_step,
            "best_fid": self.best_fid,
            "config": self.config.to_dict(),
            "generator_state_dict": self.generator.state_dict(),
            "discriminator_state_dict": self.discriminator.state_dict(),
            "ema_state_dict": self.ema.state_dict() if self.ema is not None else None,
            "opt_g_state_dict": self.opt_g.state_dict(),
            "opt_d_state_dict": self.opt_d.state_dict(),
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    def export_inference_model(self, output_path: str | Path) -> Path:
        """Export lightweight generator-only inference checkpoint (prefers EMA weights)."""
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model = self.ema.shadow if self.ema is not None else self.generator
        payload = {
            "arch": self.config.model.arch,
            "version": "2.0.0",
            "model_config": asdict(self.config.model),
            "image_size": self.config.model.image_size,
            "latent_dim": self.config.model.latent_dim,
            "attributes": list(self.config.model.attributes),
            "best_fid": None if self.best_fid == float("inf") else self.best_fid,
            "generator_state_dict": model.state_dict(),
        }
        torch.save(payload, out_path)
        return out_path

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Restore training state from a saved checkpoint."""
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.generator.load_state_dict(ckpt["generator_state_dict"])
        self.discriminator.load_state_dict(ckpt["discriminator_state_dict"])
        if self.ema is not None and ckpt.get("ema_state_dict") is not None:
            self.ema.load_state_dict(ckpt["ema_state_dict"])
        self.opt_g.load_state_dict(ckpt["opt_g_state_dict"])
        self.opt_d.load_state_dict(ckpt["opt_d_state_dict"])
        self.start_epoch = int(ckpt["epoch"]) + 1
        self.global_step = int(ckpt.get("global_step", 0))
        self.best_fid = float(ckpt.get("best_fid", float("inf")))

    def fit(
        self,
        dataloader: DataLoader,
        epochs: int | None = None,
        show_progress: bool = True,
    ) -> TrainingHistory:
        """Run the full multi-epoch training loop."""
        total_epochs = epochs if epochs is not None else self.config.training.epochs
        self.config.save_yaml(self.output_dir / "config.yaml")

        for epoch in range(self.start_epoch, total_epochs + 1):
            t0 = time.perf_counter()
            self.generator.train()
            self.discriminator.train()

            totals = {"g_loss": 0.0, "d_loss": 0.0, "attr_loss": 0.0, "d_real": 0.0, "d_fake": 0.0}
            steps = 0

            iterator = (
                tqdm(dataloader, desc=f"Epoch {epoch}/{total_epochs}", leave=False)
                if show_progress
                else dataloader
            )
            for real_imgs, real_attrs in iterator:
                stats = self.train_step(real_imgs, real_attrs)
                for k, v in stats.items():
                    totals[k] += v
                steps += 1

            elapsed = time.perf_counter() - t0
            denom = max(1, steps)

            fid_score: float | None = None
            if (
                self.config.training.eval_fid_interval > 0
                and epoch % self.config.training.eval_fid_interval == 0
            ):
                fid_score = self.evaluate_fid(
                    dataloader,
                    num_samples=min(self.config.training.fid_num_samples, len(dataloader.dataset)),
                )
                if fid_score < self.best_fid:
                    self.best_fid = fid_score
                    self.export_inference_model(self.output_dir / "pixelpersona_v2_best.pt")

            record = EpochMetrics(
                epoch=epoch,
                g_loss=totals["g_loss"] / denom,
                d_loss=totals["d_loss"] / denom,
                attr_loss=totals["attr_loss"] / denom,
                d_real_mean=totals["d_real"] / denom,
                d_fake_mean=totals["d_fake"] / denom,
                epoch_seconds=elapsed,
                fid=fid_score,
            )
            self.history.append(record)
            self.history.save(self.output_dir / "training_history.json")

            if epoch % max(1, self.config.training.sample_interval) == 0:
                self.save_sample_grid(epoch)

            if epoch % max(1, self.config.training.checkpoint_interval) == 0 or epoch == total_epochs:
                self.save_checkpoint(epoch)
                self.export_inference_model(self.output_dir / "pixelpersona_v2_latest.pt")

            fid_str = f" | FID: {fid_score:.2f}" if fid_score is not None else ""
            print(
                f"Epoch {epoch:03d}/{total_epochs:03d} | "
                f"G: {record.g_loss:.4f} | D: {record.d_loss:.4f} | "
                f"Attr: {record.attr_loss:.4f} | Time: {elapsed:.1f}s{fid_str}"
            )

        return self.history
