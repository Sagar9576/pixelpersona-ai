"""CLI script to evaluate a PixelPersona checkpoint (latency + optional FID)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from pixelpersona.inference.engine import FaceSynthesizer
from pixelpersona.training.dataset import CelebADataset, create_dataloader
from pixelpersona.training.metrics import FIDCalculator


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a PixelPersona generator checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/legacy_dcgan64.pt"),
        help="Path to .pt or .keras generator checkpoint.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional CelebA directory to compute FID against real faces.",
    )
    parser.add_argument("--num-samples", type=int, default=512, help="Samples for FID evaluation.")
    parser.add_argument("--runs", type=int, default=20, help="Latency warmup/benchmark iterations.")
    args = parser.parse_args()

    engine = FaceSynthesizer.from_checkpoint(args.checkpoint)
    info = engine.model_info()
    print(f"Model: {info['arch']} | Resolution: {info['image_size']}x{info['image_size']} | "
          f"Params: {info['num_parameters']:,} | Device: {info['device']}")

    # Warmup + latency benchmark
    _ = engine.generate_single(seed=0)
    t0 = time.perf_counter()
    for i in range(args.runs):
        _ = engine.generate_single(seed=i + 1)
    avg_ms = (time.perf_counter() - t0) / args.runs * 1000.0
    print(f"Single-face inference latency: {avg_ms:.2f} ms ({1000.0 / avg_ms:.1f} faces/sec)")

    if args.data_dir is not None:
        dataset = CelebADataset(
            data_dir=args.data_dir,
            image_size=engine.image_size,
            attributes=engine.attributes,
            max_samples=args.num_samples,
            horizontal_flip=False,
        )
        loader = create_dataloader(dataset, batch_size=64, num_workers=0, shuffle=False, drop_last=False)
        real_all = torch.cat([imgs for imgs, _ in loader], dim=0)[: args.num_samples]

        fake_chunks = []
        remaining = real_all.shape[0]
        seed = 100
        while remaining > 0:
            batch = min(64, remaining)
            z = engine.sample_latent(batch=batch, seed=seed)
            fake_chunks.append(engine.generate_tensors(z).cpu())
            remaining -= batch
            seed += 1
        fake_all = torch.cat(fake_chunks, dim=0)

        fid_calc = FIDCalculator(device=engine.device)
        fid = fid_calc.compute(real_all, fake_all)
        print(f"FID ({fid_calc.backend}, n={len(real_all)}): {fid:.2f}")


if __name__ == "__main__":
    main()
