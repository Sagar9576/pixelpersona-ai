"""CLI entrypoint for training PixelPersona AI v2 Conditional ResNet-GAN."""

from __future__ import annotations

import argparse
from pathlib import Path

from pixelpersona.config import ExperimentConfig
from pixelpersona.training.dataset import CelebADataset, SyntheticFaceDataset, create_dataloader
from pixelpersona.training.trainer import GANTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PixelPersona AI v2 Conditional GAN.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/dcgan_v2_64.yaml"),
        help="Path to YAML experiment config.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to CelebA root directory (containing img_align_celeba and list_attr_celeba.csv).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use lightweight synthetic dataset for local CPU smoke-testing.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override total epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit dataset size.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output directory.")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from checkpoint .pt.")
    parser.add_argument(
        "--export-model",
        type=Path,
        default=None,
        help="Optional final path to export the EMA inference generator checkpoint.",
    )
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)

    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.output_dir is not None:
        cfg.training.output_dir = str(args.output_dir)

    if args.synthetic:
        dataset = SyntheticFaceDataset(
            num_samples=args.max_samples or 64,
            image_size=cfg.model.image_size,
            num_attributes=cfg.model.num_attributes,
            seed=cfg.training.seed,
        )
        cfg.training.num_workers = 0
        print(f"Using SyntheticFaceDataset ({len(dataset)} samples) for local verification.")
    else:
        if args.data_dir is None:
            raise SystemExit("Please pass --data-dir <celeba_root> or use --synthetic for smoke tests.")
        dataset = CelebADataset(
            data_dir=args.data_dir,
            image_size=cfg.model.image_size,
            crop_size=cfg.training.celeba_crop_size,
            attributes=cfg.model.attributes,
            max_samples=args.max_samples,
        )
        print(
            f"Loaded CelebA dataset: {len(dataset):,} images | "
            f"attributes={'loaded' if dataset.has_real_attributes else 'unconditional fallback'}"
        )

    loader = create_dataloader(
        dataset,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
    )

    trainer = GANTrainer(
        cfg,
        device=args.device,
        allow_fid_download=not args.synthetic,
    )
    if args.resume is not None:
        trainer.load_checkpoint(args.resume)
        print(f"Resumed from {args.resume} at epoch {trainer.start_epoch}.")

    trainer.fit(loader, epochs=cfg.training.epochs)

    if args.export_model is not None:
        out = trainer.export_inference_model(args.export_model)
        print(f"Exported inference model to {out}")


if __name__ == "__main__":
    main()
