"""Convert the original Keras v1 generator archive (.keras) to PyTorch (.pt)."""

from __future__ import annotations

import argparse
from pathlib import Path

from pixelpersona.models.legacy_dcgan import convert_keras_generator


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert generator_model_final.keras into a PyTorch checkpoint."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("generator_model_final.keras"),
        help="Path to the .keras generator archive.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/legacy_dcgan64.pt"),
        help="Destination path for the converted PyTorch checkpoint.",
    )
    args = parser.parse_args()

    model = convert_keras_generator(args.input, args.output)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Converted {args.input} -> {args.output} ({num_params:,} parameters)")


if __name__ == "__main__":
    main()
