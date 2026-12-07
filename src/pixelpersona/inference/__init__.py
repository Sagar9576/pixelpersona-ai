"""Inference, latent-space math, and automatic Photo-to-Persona utilities."""

from pixelpersona.inference.engine import FaceSynthesizer, SynthesisResult, discover_checkpoints
from pixelpersona.inference.face_mixer import (
    FaceMixResult,
    align_face_canonical,
    create_ai_hybrid_persona,
    detect_face_landmarks,
    geometric_morph_sequence,
    mix_two_faces,
)
from pixelpersona.inference.latent import (
    latent_arithmetic,
    lerp,
    sample_latent,
    slerp,
    slerp_sequence,
)
from pixelpersona.inference.persona_studio import (
    AutoPersonaPack,
    auto_align_face,
    build_smooth_blend_morph,
    generate_auto_personas,
    restore_gan_face,
)

__all__ = [
    "AutoPersonaPack",
    "FaceSynthesizer",
    "SynthesisResult",
    "auto_align_face",
    "build_smooth_blend_morph",
    "discover_checkpoints",
    "generate_auto_personas",
    "latent_arithmetic",
    "lerp",
    "restore_gan_face",
    "sample_latent",
    "slerp",
    "slerp_sequence",
]
