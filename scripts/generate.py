"""CLI for generating synthetic faces, contact sheets, and SLERP morphing GIFs."""

from __future__ import annotations

import argparse
from pathlib import Path

from pixelpersona.inference.engine import (
    FaceSynthesizer,
    images_to_gif_bytes,
    images_to_grid,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate faces or morph GIFs with PixelPersona AI.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/legacy_dcgan64.pt"),
        help="Path to .pt or .keras checkpoint.",
    )
    parser.add_argument("--mode", choices=["grid", "morph"], default="grid")
    parser.add_argument("--count", type=int, default=16, help="Number of faces for grid mode.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-end", type=int, default=128, help="Target seed for morph mode.")
    parser.add_argument("--steps", type=int, default=16, help="Morph frames.")
    parser.add_argument("--truncation", type=float, default=0.85)
    parser.add_argument("--upscale", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("outputs/generated.png"))
    args = parser.parse_args()

    engine = FaceSynthesizer.from_checkpoint(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "grid":
        res = engine.generate_batch(
            count=args.count,
            seed=args.seed,
            truncation=args.truncation,
            upscale=args.upscale,
            sharpen=args.upscale > 1,
        )
        cols = int(args.count**0.5) or 1
        grid = images_to_grid(res.images, cols=cols)
        grid.save(args.output)
        print(f"Saved {args.count}-face grid to {args.output} ({res.latency_ms:.1f} ms)")
    else:
        res, _ = engine.morph(
            seed_start=args.seed,
            seed_end=args.seed_end,
            steps=args.steps,
            truncation=args.truncation,
            upscale=args.upscale,
            sharpen=args.upscale > 1,
        )
        out = args.output.with_suffix(".gif")
        out.write_bytes(images_to_gif_bytes(res.images, fps=8, boomerang=True))
        print(f"Saved {args.steps}-frame SLERP morph GIF to {out} ({res.latency_ms:.1f} ms)")


if __name__ == "__main__":
    main()
