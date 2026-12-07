"""Integration tests for FaceSynthesizer, PGAN architecture, auto photo personas, and exports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pixelpersona.inference.engine import (
    FaceSynthesizer,
    images_to_gif_bytes,
    images_to_grid,
    images_to_zip_bytes,
)
from pixelpersona.inference.face_mixer import (
    create_ai_hybrid_persona,
    geometric_morph_sequence,
    mix_two_faces,
)
from pixelpersona.inference.persona_studio import (
    auto_align_face,
    build_smooth_blend_morph,
    generate_auto_personas,
    restore_gan_face,
)
from pixelpersona.models.pgan_hq import CelebAHQPGANGenerator


def test_legacy_checkpoint_inference_and_exports() -> None:
    ckpt = Path("models/legacy_dcgan64.pt")
    assert ckpt.exists(), "Expected converted models/legacy_dcgan64.pt checkpoint"

    engine = FaceSynthesizer.from_checkpoint(ckpt, device="cpu")
    info = engine.model_info()
    assert info["arch"] == "legacy_dcgan_v1"
    assert info["image_size"] == 64

    single = engine.generate_single(seed=42, truncation=0.8, latent_overrides={0: 1.5}, upscale=2)
    assert len(single.images) == 1
    assert single.images[0].size == (128, 128)

    morph_res, alphas = engine.morph(seed_start=1, seed_end=2, steps=6, method="slerp")
    assert len(morph_res.images) == 6
    assert len(alphas) == 6

    gif_bytes = images_to_gif_bytes(morph_res.images, fps=6, boomerang=True)
    assert gif_bytes[:6] in (b"GIF87a", b"GIF89a")

    grid = images_to_grid(morph_res.images, cols=3)
    assert grid.width > 64 * 3

    zip_bytes = images_to_zip_bytes(morph_res.images)
    assert zip_bytes[:2] == b"PK"

    arith = engine.arithmetic(seed_a=1, seed_b=2, seed_c=3)
    assert set(arith.keys()) == {"a", "b", "c", "result"}


def test_auto_photo_to_persona_pipeline() -> None:
    rng = np.random.default_rng(0)
    raw_arr = rng.integers(30, 220, size=(320, 240, 3), dtype=np.uint8)
    raw_img = Image.fromarray(raw_arr, mode="RGB")

    aligned, _ = auto_align_face(raw_img, target_size=256)
    assert aligned.size == (256, 256)

    pack = generate_auto_personas(raw_img, target_size=256)
    assert pack.aligned_original.size == (256, 256)
    assert set(pack.styles.keys()) == {
        "Studio Magazine HD",
        "Golden Hour Cinema",
        "Cyberpunk Split-Light",
        "Anime Cel Portrait",
        "PixelPersona Retro",
        "Editorial Noir",
    }
    for styled in pack.styles.values():
        assert styled.size == (256, 256)

    zip_dict = images_to_zip_bytes(pack.styles)
    assert zip_dict[:2] == b"PK"

    morph_frames = build_smooth_blend_morph(
        pack.styles["Studio Magazine HD"], pack.styles["Golden Hour Cinema"], steps=6, size=128
    )
    assert len(morph_frames) == 6
    assert morph_frames[0].size == (128, 128)

    cleaned = restore_gan_face(raw_img)
    assert cleaned.size == raw_img.size


def test_pgan_hq_architecture_forward() -> None:
    # Fast lightweight 32x32 shape test of the PGAN generator topology
    gen = CelebAHQPGANGenerator(latent_dim=64, scale_depths=(32, 32, 16, 8)).eval()
    with torch.no_grad():
        out = gen(torch.randn(2, 64))
    assert out.shape == (2, 3, 32, 32)
    assert out.min().item() >= -1.0 and out.max().item() <= 1.0


def test_face_mixer_and_geometric_morph() -> None:
    # Use two real portraits from the checked-in HD gallery strip to verify 478-landmark alignment
    gallery = Image.open("assets/screenshots/studio_hd_gallery.png").convert("RGB")
    face_a = gallery.crop((8, 8, 264, 264))
    face_b = gallery.crop((272, 8, 528, 264))

    mix_res = mix_two_faces(face_a, face_b, alpha=0.5, target_size=256, already_aligned=True)
    assert mix_res.image.size == (256, 256)
    assert mix_res.landmarks_matched is True

    hybrid_res = create_ai_hybrid_persona(
        face_a, face_b, mix_strength=0.45, target_size=256, user_already_aligned=True
    )
    assert hybrid_res.image.size == (256, 256)
    assert hybrid_res.landmarks_matched is True

    frames, matched = geometric_morph_sequence(
        face_a, face_b, steps=4, size=192, already_aligned=True
    )
    assert len(frames) == 4
    assert matched is True
    assert frames[0].size == (192, 192)
