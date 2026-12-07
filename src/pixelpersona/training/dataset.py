"""CelebA dataset loader with face-preserving center cropping and attribute parsing."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from pixelpersona.config import DEFAULT_ATTRIBUTES


def build_face_transforms(
    image_size: int = 64,
    crop_size: int = 148,
    horizontal_flip: bool = True,
) -> transforms.Compose:
    """Face-preserving preprocessing for CelebA (178x218 -> square crop -> resize).

    Center-cropping 148x148 removes the excess vertical border of CelebA portraits
    so faces retain natural aspect ratios instead of being stretched vertically.
    """
    ops: list = [
        transforms.CenterCrop(crop_size),
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
    ]
    if horizontal_flip:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    return transforms.Compose(ops)


def _find_image_dir(root: Path) -> Path:
    """Locate the directory containing CelebA .jpg images across common Kaggle/Colab layouts."""
    candidates = [
        root / "img_align_celeba" / "img_align_celeba",
        root / "img_align_celeba",
        root / "images",
        root,
    ]
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*.jpg")):
            return cand
    raise FileNotFoundError(
        f"No .jpg images found under {root}. Expected CelebA img_align_celeba folder."
    )


def _find_attr_file(root: Path) -> Path | None:
    """Locate list_attr_celeba.csv or list_attr_celeba.txt if available."""
    for name in ("list_attr_celeba.csv", "list_attr_celeba.txt"):
        for cand in (root / name, root.parent / name):
            if cand.is_file():
                return cand
    return None


def _parse_attribute_file(
    attr_path: Path,
    selected_attributes: list[str],
) -> dict[str, np.ndarray]:
    """Parse CelebA CSV or whitespace-delimited attribute table into {-1, +1} vectors."""
    mapping: dict[str, np.ndarray] = {}
    if attr_path.suffix.lower() == ".csv":
        with attr_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            img_col = fieldnames[0]
            missing = [a for a in selected_attributes if a not in fieldnames]
            if missing:
                raise ValueError(f"Attributes not found in {attr_path.name}: {missing}")
            for row in reader:
                vec = np.array(
                    [1.0 if float(row[a]) > 0 else -1.0 for a in selected_attributes],
                    dtype=np.float32,
                )
                mapping[row[img_col].strip()] = vec
    else:
        with attr_path.open("r", encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        # Standard CelebA txt format: line 0 = count, line 1 = header, line 2+ = rows
        header = lines[1].split() if lines[0].isdigit() else lines[0].split()
        start_idx = 2 if lines[0].isdigit() else 1
        col_indices = [header.index(a) for a in selected_attributes]
        for line in lines[start_idx:]:
            parts = line.split()
            fname = parts[0]
            vals = parts[1:]
            vec = np.array(
                [1.0 if float(vals[idx]) > 0 else -1.0 for idx in col_indices],
                dtype=np.float32,
            )
            mapping[fname] = vec
    return mapping


class CelebADataset(Dataset):
    """CelebA image + facial attribute dataset for Conditional GAN training."""

    def __init__(
        self,
        data_dir: str | Path,
        image_size: int = 64,
        crop_size: int = 148,
        attributes: list[str] | None = None,
        attr_file: str | Path | None = None,
        max_samples: int | None = None,
        horizontal_flip: bool = True,
    ) -> None:
        self.root = Path(data_dir)
        self.image_dir = _find_image_dir(self.root)
        self.attributes = list(attributes) if attributes is not None else list(DEFAULT_ATTRIBUTES)
        self.transform = build_face_transforms(
            image_size=image_size,
            crop_size=crop_size,
            horizontal_flip=horizontal_flip,
        )

        self.image_paths = sorted(self.image_dir.glob("*.jpg"))
        if max_samples is not None:
            self.image_paths = self.image_paths[:max_samples]

        resolved_attr = Path(attr_file) if attr_file is not None else _find_attr_file(self.root)
        self.attr_map: dict[str, np.ndarray] = {}
        if self.attributes and resolved_attr is not None and resolved_attr.is_file():
            self.attr_map = _parse_attribute_file(resolved_attr, self.attributes)
            # Keep only images that have matching attribute labels
            self.image_paths = [p for p in self.image_paths if p.name in self.attr_map]

        self.has_real_attributes = bool(self.attr_map)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[index]
        with Image.open(img_path) as img:
            tensor = self.transform(img.convert("RGB"))

        if self.attributes:
            if img_path.name in self.attr_map:
                attr_vec = torch.from_numpy(self.attr_map[img_path.name])
            else:
                attr_vec = torch.zeros(len(self.attributes), dtype=torch.float32)
        else:
            attr_vec = torch.zeros(0, dtype=torch.float32)
        return tensor, attr_vec


class SyntheticFaceDataset(Dataset):
    """Lightweight deterministic synthetic face-like dataset for CI & local smoke tests."""

    def __init__(
        self,
        num_samples: int = 64,
        image_size: int = 64,
        num_attributes: int = 12,
        seed: int = 42,
    ) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_attributes = num_attributes
        rng = np.random.default_rng(seed)

        # Generate simple smooth oval-gradient synthetic images in [-1, 1]
        yy, xx = np.mgrid[-1:1 : complex(0, image_size), -1:1 : complex(0, image_size)]
        oval = ((xx / 0.65) ** 2 + (yy / 0.8) ** 2 <= 1.0).astype(np.float32)
        self.images = np.zeros((num_samples, 3, image_size, image_size), dtype=np.float32)
        self.attrs = rng.choice([-1.0, 1.0], size=(num_samples, num_attributes)).astype(np.float32)

        for i in range(num_samples):
            skin = rng.uniform(0.2, 0.8, size=(3, 1, 1)).astype(np.float32)
            bg = rng.uniform(-0.8, -0.2, size=(3, 1, 1)).astype(np.float32)
            noise = rng.normal(0.0, 0.05, size=(3, image_size, image_size)).astype(np.float32)
            img = oval[None, :, :] * skin + (1.0 - oval[None, :, :]) * bg + noise
            self.images[i] = np.clip(img, -1.0, 1.0)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.images[index]),
            torch.from_numpy(self.attrs[index]),
        )


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 128,
    num_workers: int = 2,
    shuffle: bool = True,
    pin_memory: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    """Create an optimized PyTorch DataLoader for GAN training."""
    effective_drop_last = drop_last and len(dataset) >= batch_size
    return DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=effective_drop_last,
        persistent_workers=num_workers > 0,
    )
