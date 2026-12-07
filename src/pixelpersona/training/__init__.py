"""Training pipeline modules for PixelPersona AI."""

from pixelpersona.training.augment import diff_augment
from pixelpersona.training.dataset import CelebADataset, SyntheticFaceDataset, create_dataloader
from pixelpersona.training.losses import (
    attribute_loss,
    discriminator_loss,
    generator_loss,
    r1_gradient_penalty,
)
from pixelpersona.training.metrics import FIDCalculator, TrainingHistory
from pixelpersona.training.trainer import GANTrainer

__all__ = [
    "CelebADataset",
    "FIDCalculator",
    "GANTrainer",
    "SyntheticFaceDataset",
    "TrainingHistory",
    "attribute_loss",
    "create_dataloader",
    "diff_augment",
    "discriminator_loss",
    "generator_loss",
    "r1_gradient_penalty",
]
