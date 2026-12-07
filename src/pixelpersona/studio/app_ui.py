"""PixelPersona AI Studio — Zero-friction Photo-to-Persona & Photorealistic HD Face Studio."""

from __future__ import annotations

import hashlib
import io
import json
import random
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

from pixelpersona.config import ATTRIBUTE_DISPLAY_LABELS
from pixelpersona.inference.engine import (
    FaceSynthesizer,
    discover_checkpoints,
    images_to_gif_bytes,
    images_to_grid,
    images_to_png_bytes,
    images_to_zip_bytes,
)
from pixelpersona.inference.persona_studio import (
    build_smooth_blend_morph,
    generate_auto_personas,
)
from pixelpersona.studio.styles import STUDIO_CSS

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STUDIO_HD_ID = "__studio_hd_256__"


@st.cache_resource(show_spinner="Preparing photorealistic Studio HD (256×256) face engine...")
def _load_studio_hd() -> FaceSynthesizer:
    return FaceSynthesizer.from_pretrained_hd()


@st.cache_resource(show_spinner="Loading custom generator checkpoint...")
def _load_checkpoint_engine(checkpoint_path: str) -> FaceSynthesizer:
    return FaceSynthesizer.from_checkpoint(checkpoint_path)


@st.cache_data(show_spinner=False)
def _cached_auto_personas(image_bytes: bytes) -> tuple[bool, Image.Image, dict[str, Image.Image], bytes]:
    """Cache automatic 5-style persona generation + animated morph GIF per uploaded image."""
    img = Image.open(io.BytesIO(image_bytes))
    pack = generate_auto_personas(img, target_size=512)
    morph_frames = build_smooth_blend_morph(
        pack.styles["Studio HD Portrait"],
        pack.styles["PixelPersona Art"],
        steps=10,
        size=384,
    )
    gif_bytes = images_to_gif_bytes(morph_frames, fps=8, boomerang=True)
    return pack.face_detected, pack.aligned_original, pack.styles, gif_bytes


def _discover_training_histories(root: Path) -> list[Path]:
    return (
        sorted((root / "outputs").glob("**/training_history.json"))
        if (root / "outputs").exists()
        else []
    )


def _load_default_or_selected_engine() -> tuple[FaceSynthesizer | None, float, int, bool]:
    """Keep the sidebar effortless by default; tuck ML tuning inside an Advanced expander."""
    st.sidebar.markdown("## PixelPersona AI")
    st.sidebar.caption("Automatic studio defaults are active — just upload a photo or click Generate.")

    checkpoints = discover_checkpoints(PROJECT_ROOT)
    engine_options: list[tuple[str, str]] = [
        ("Studio HD — CelebA-HQ 256×256 (Recommended)", STUDIO_HD_ID)
    ]
    for p in checkpoints:
        rel = str(p.relative_to(PROJECT_ROOT))
        label = (
            f"Custom v2 Conditional ({p.name})"
            if "v2" in p.name.lower()
            else f"Legacy v1 DCGAN 64×64 ({p.name})"
        )
        engine_options.append((label, str(PROJECT_ROOT / rel)))

    selected_id = STUDIO_HD_ID
    truncation = 0.78
    upscale = 2
    sharpen = True

    with st.sidebar.expander("Advanced Studio Settings", expanded=False):
        labels = [lbl for lbl, _ in engine_options]
        choice_lbl = st.selectbox("AI Face Engine", options=labels, index=0)
        selected_id = dict(engine_options)[choice_lbl]

        uploaded_ckpt = st.file_uploader(
            "Load Custom Trained Checkpoint (.pt)",
            type=["pt"],
            help="Upload a pixelpersona_v2_best.pt exported from Colab.",
        )
        if uploaded_ckpt is not None:
            tmp_dir = Path(tempfile.gettempdir()) / "pixelpersona_uploads"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            dest = tmp_dir / uploaded_ckpt.name
            dest.write_bytes(uploaded_ckpt.getvalue())
            selected_id = str(dest)
            st.success(f"Loaded `{uploaded_ckpt.name}`")

        truncation = st.slider(
            "Realism vs. Diversity (ψ)",
            min_value=0.40,
            max_value=1.15,
            value=0.78,
            step=0.05,
        )
        upscale_choice = st.select_slider(
            "Output Upscaling",
            options=["1x Native", "2x HD", "4x Ultra"],
            value="2x HD",
        )
        upscale = int(upscale_choice[0])
        sharpen = st.toggle("Crisp Detail Sharpening", value=True)

    engine: FaceSynthesizer | None = None
    if selected_id == STUDIO_HD_ID:
        try:
            engine = _load_studio_hd()
        except Exception as exc:
            st.sidebar.warning(f"Studio HD unavailable offline ({exc}); falling back to local model.")
            if checkpoints:
                engine = _load_checkpoint_engine(str(checkpoints[0]))
    else:
        engine = _load_checkpoint_engine(selected_id)

    if engine is None:
        st.sidebar.error("No AI model engine could be loaded.")
        return None, truncation, upscale, sharpen

    # Auto-adjust upscale so 64x64 legacy models still display cleanly without huge blur
    if engine.image_size >= 256 and upscale > 2:
        upscale = 2
    elif engine.image_size <= 64 and upscale < 4:
        upscale = 4

    info = engine.model_info()
    st.sidebar.divider()
    arch_friendly = {
        "pgan_celebahq_256": "Studio HD PGAN (256×256)",
        "conditional_resgan_v2": "Conditional ResGAN v2",
        "legacy_dcgan_v1": "Legacy DCGAN v1 (Restored)",
    }.get(info["arch"], info["arch"])
    st.sidebar.markdown(
        f"**Active Engine:** `{arch_friendly}`  \n"
        f"**Native Output:** `{info['image_size']}×{info['image_size']}`  \n"
        f"**Compute:** `{info['device'].upper()}`"
    )
    return engine, truncation, upscale, sharpen


def _render_hero(engine: FaceSynthesizer) -> None:
    info = engine.model_info()
    engine_tag = {
        "pgan_celebahq_256": "Studio HD 256×256 Photorealistic Engine",
        "conditional_resgan_v2": f"Conditional ResGAN v2 · {info['num_attributes']} Attributes",
        "legacy_dcgan_v1": "Legacy DCGAN v1 · Auto-Restored",
    }.get(info["arch"], info["arch"])
    st.markdown(
        f"""
        <div class="pp-hero">
            <span class="pp-badge pp-badge-green">Auto Studio Mode</span>
            <span class="pp-badge">{engine_tag}</span>
            <span class="pp-badge">512×512 Crisp Output</span>
            <h1>PixelPersona AI Studio</h1>
            <p>Upload any portrait for instant automatic HD enhancement & 5 stylized personas,
            or synthesize fresh photorealistic AI faces and smooth morph GIFs in one click.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_photo_to_persona_tab(engine: FaceSynthesizer, truncation: float) -> None:
    st.subheader("Upload Any Photo → Instant Automatic Personas")
    st.caption(
        "No manual setup needed. Upload a portrait and PixelPersona automatically detects the face, "
        "balances studio lighting, and creates 5 crisp 512×512 personas plus an animated morph GIF."
    )

    up_col, sample_col = st.columns([2.4, 1.0], gap="medium")
    with up_col:
        uploaded = st.file_uploader(
            "Upload Portrait Photo (JPG, PNG, WebP)",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )
    with sample_col:
        if st.button("✨ Try Instant HD Sample Photo", use_container_width=True, type="primary"):
            sample_seed = random.randint(10, 9999)
            res = engine.generate_single(
                seed=sample_seed,
                truncation=min(truncation, 0.78),
                upscale=2 if engine.image_size >= 256 else 4,
                sharpen=True,
            )
            st.session_state["sample_photo_bytes"] = images_to_png_bytes(res.images[0])
            st.session_state["sample_photo_label"] = f"AI Sample #{sample_seed}"

    active_bytes: bytes | None = None
    source_name = "persona"
    if uploaded is not None:
        active_bytes = uploaded.getvalue()
        source_name = Path(uploaded.name).stem
    elif "sample_photo_bytes" in st.session_state:
        active_bytes = st.session_state["sample_photo_bytes"]
        source_name = st.session_state.get("sample_photo_label", "sample").lower().replace(" ", "_")

    if active_bytes is None:
        st.info(
            "Drop a portrait photo above — or click **✨ Try Instant HD Sample Photo** — "
            "to automatically generate your 5 crisp 512×512 personas and animated morph GIF."
        )
        return

    with st.spinner("Auto-aligning face, enhancing studio lighting, and creating your 5 personas..."):
        face_detected, aligned_orig, styles, gif_bytes = _cached_auto_personas(active_bytes)

    digest = hashlib.md5(active_bytes).hexdigest()[:6]

    status_col1, status_col2 = st.columns([2, 1])
    with status_col1:
        if face_detected:
            st.success("Face detected and auto-framed at 512×512 — all 5 personas ready!")
        else:
            st.success("Auto square-framed at 512×512 — all 5 personas ready!")
    with status_col2:
        st.download_button(
            label="Download All 5 Personas (ZIP)",
            data=images_to_zip_bytes(styles),
            file_name=f"pixelpersona_{source_name}_{digest}.zip",
            mime="application/zip",
            use_container_width=True,
            type="primary",
        )

    # Highlight Before -> Studio HD -> PixelPersona Art + Animated Morph GIF
    st.markdown("##### Instant Studio Highlights")
    h1, h2, h3, h4 = st.columns(4, gap="medium")
    with h1:
        st.image(aligned_orig, caption="Auto-Aligned Original", use_container_width=True)
    with h2:
        st.image(styles["Studio HD Portrait"], caption="Studio HD Portrait", use_container_width=True)
        st.download_button(
            "Download PNG",
            data=images_to_png_bytes(styles["Studio HD Portrait"]),
            file_name=f"{source_name}_studio_hd.png",
            mime="image/png",
            use_container_width=True,
            key=f"dl_hd_{digest}",
        )
    with h3:
        st.image(styles["PixelPersona Art"], caption="PixelPersona Art", use_container_width=True)
        st.download_button(
            "Download PNG",
            data=images_to_png_bytes(styles["PixelPersona Art"]),
            file_name=f"{source_name}_pixel_art.png",
            mime="image/png",
            use_container_width=True,
            key=f"dl_px_{digest}",
        )
    with h4:
        st.image(gif_bytes, caption="Auto Morph GIF", use_container_width=True)
        st.download_button(
            "Download GIF",
            data=gif_bytes,
            file_name=f"{source_name}_morph.gif",
            mime="image/gif",
            use_container_width=True,
            key=f"dl_gif_{digest}",
        )

    st.divider()
    st.markdown("##### Additional Automatic Persona Styles")
    extra_keys = ["Cyber Neon", "Digital Illustration", "Editorial Noir"]
    e_cols = st.columns(3, gap="medium")
    for idx, key in enumerate(extra_keys):
        with e_cols[idx]:
            st.image(styles[key], caption=key, use_container_width=True)
            st.download_button(
                f"Download {key}",
                data=images_to_png_bytes(styles[key]),
                file_name=f"{source_name}_{key.lower().replace(' ', '_')}.png",
                mime="image/png",
                use_container_width=True,
                key=f"dl_extra_{idx}_{digest}",
            )


def _render_ai_generator_tab(
    engine: FaceSynthesizer,
    truncation: float,
    upscale: int,
    sharpen: bool,
) -> None:
    st.subheader("One-Click Photorealistic AI Face Generator")
    st.caption(
        "Synthesize completely new, non-existent human portraits in one click with optimal studio defaults."
    )

    # Curated clean starting seed that renders a crisp face immediately on load
    st.session_state.setdefault("gen_seed", 45)
    st.session_state.setdefault("gen_mode", "Single Portrait")
    for idx in range(4):
        st.session_state.setdefault(f"latent_z_{idx}", 0.0)

    c1, c2, c3 = st.columns([1.4, 1.4, 1.2])
    with c1:
        if st.button("✨ Generate New Face", use_container_width=True, type="primary"):
            st.session_state.gen_seed = random.randint(1, 999_999)
            st.rerun()
    with c2:
        mode = st.radio(
            "View Mode",
            ["Single Portrait", "4-Face Studio Grid"],
            horizontal=True,
            label_visibility="collapsed",
            key="gen_mode",
        )
    with c3:
        st.markdown(f"<div style='padding-top:0.45rem;color:#94a3b8;'>Seed: <code>#{st.session_state.gen_seed}</code></div>", unsafe_allow_html=True)

    overrides: dict[int, float] = {}
    attr_values: dict[str, float] | None = None

    with st.expander("Optional: Fine-Tune Seed, Latent Space & Attributes", expanded=False):
        seed_in = int(
            st.number_input(
                "Lock Identity Seed",
                min_value=0,
                max_value=999_999,
                value=int(st.session_state.gen_seed),
                step=1,
            )
        )
        st.session_state.gen_seed = seed_in

        z_cols = st.columns(2)
        for idx in range(4):
            with z_cols[idx % 2]:
                val = st.slider(
                    f"Latent Direction z[{idx}]",
                    -2.5,
                    2.5,
                    float(st.session_state[f"latent_z_{idx}"]),
                    0.1,
                    key=f"s_z_{idx}",
                )
                st.session_state[f"latent_z_{idx}"] = val
                if abs(val) > 1e-6:
                    overrides[idx] = val

        if engine.supports_attributes:
            st.markdown("##### Facial Attribute Sliders (v2 Conditional)")
            attr_values = {}
            a_cols = st.columns(2)
            for idx, attr_name in enumerate(engine.attributes):
                label = ATTRIBUTE_DISPLAY_LABELS.get(attr_name, attr_name.replace("_", " "))
                st.session_state.setdefault(f"attr_{attr_name}", 0.0)
                with a_cols[idx % 2]:
                    attr_values[attr_name] = st.slider(
                        label, -1.0, 1.0, float(st.session_state[f"attr_{attr_name}"]), 0.1
                    )
                    st.session_state[f"attr_{attr_name}"] = attr_values[attr_name]

    seed = int(st.session_state.gen_seed)

    if mode == "Single Portrait":
        with st.spinner("Synthesizing studio portrait..."):
            result = engine.generate_single(
                seed=seed,
                truncation=truncation,
                latent_overrides=overrides,
                attr_values=attr_values,
                upscale=upscale,
                sharpen=sharpen,
            )
        face = result.images[0]
        p_col, info_col = st.columns([1.2, 1.0], gap="large")
        with p_col:
            st.image(face, use_container_width=True)
        with info_col:
            st.markdown("##### Ready to Use")
            m1, m2 = st.columns(2)
            m1.metric("Output Size", f"{result.resolution}×{result.resolution}")
            m2.metric("Render Time", f"{result.latency_ms:.0f} ms")
            st.download_button(
                label="Download HD Portrait (PNG)",
                data=images_to_png_bytes(face),
                file_name=f"pixelpersona_ai_seed{seed}_{result.resolution}px.png",
                mime="image/png",
                use_container_width=True,
                type="primary",
            )
            if st.button("Send This Face to Photo → AI Persona", use_container_width=True):
                st.session_state["sample_photo_bytes"] = images_to_png_bytes(face)
                st.session_state["sample_photo_label"] = f"ai_seed_{seed}"
                st.success("Sent! Switch to the **Photo → AI Persona** tab to view all 5 stylized personas.")
    else:
        with st.spinner("Synthesizing 4-face studio grid..."):
            res = engine.generate_batch(
                count=4,
                seed=seed,
                truncation=truncation,
                attr_values=attr_values,
                upscale=upscale,
                sharpen=sharpen,
            )
        row1 = st.columns(2, gap="medium")
        row2 = st.columns(2, gap="medium")
        row1[0].image(res.images[0], caption="Persona #1", use_container_width=True)
        row1[1].image(res.images[1], caption="Persona #2", use_container_width=True)
        row2[0].image(res.images[2], caption="Persona #3", use_container_width=True)
        row2[1].image(res.images[3], caption="Persona #4", use_container_width=True)

        sheet = images_to_grid(res.images, cols=2, padding=6)
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download Contact Sheet (PNG)",
            data=images_to_png_bytes(sheet),
            file_name=f"pixelpersona_grid_seed{seed}.png",
            mime="image/png",
            use_container_width=True,
        )
        dl2.download_button(
            "Download All 4 Faces (ZIP)",
            data=images_to_zip_bytes(res.images, prefix=f"persona_seed{seed}"),
            file_name=f"pixelpersona_4pack_seed{seed}.zip",
            mime="application/zip",
            use_container_width=True,
        )


def _render_morph_tab(
    engine: FaceSynthesizer,
    truncation: float,
    upscale: int,
    sharpen: bool,
) -> None:
    st.subheader("Smooth Face Morph Studio & Animated GIF")
    st.caption("Morph smoothly between two AI faces via SLERP, or upload any two photos to morph them automatically.")

    morph_source = st.radio(
        "Morph Source",
        ["Auto AI Face Morph (SLERP)", "Upload 2 Photos to Morph"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if morph_source == "Upload 2 Photos to Morph":
        u1, u2 = st.columns(2, gap="medium")
        with u1:
            photo_a = st.file_uploader("Upload Photo A", type=["jpg", "jpeg", "png", "webp"], key="morph_up_a")
        with u2:
            photo_b = st.file_uploader("Upload Photo B", type=["jpg", "jpeg", "png", "webp"], key="morph_up_b")

        if photo_a is None or photo_b is None:
            st.info("Upload both **Photo A** and **Photo B** — PixelPersona will automatically align both faces and create a smooth animated morph GIF.")
            return

        with st.spinner("Auto-aligning faces and rendering animated morph GIF..."):
            pack_a = generate_auto_personas(Image.open(photo_a), target_size=384)
            pack_b = generate_auto_personas(Image.open(photo_b), target_size=384)
            frames = build_smooth_blend_morph(
                pack_a.styles["Studio HD Portrait"],
                pack_b.styles["Studio HD Portrait"],
                steps=10,
                size=384,
            )
            gif_bytes = images_to_gif_bytes(frames, fps=8, boomerang=True)
            strip = images_to_grid(frames[::2], cols=5, padding=4)

        left, right = st.columns([1, 1.5], gap="large")
        with left:
            st.image(gif_bytes, caption="Smooth Photo Morph GIF", use_container_width=True)
            st.download_button(
                "Download Animated Morph GIF",
                data=gif_bytes,
                file_name="pixelpersona_photo_morph.gif",
                mime="image/gif",
                use_container_width=True,
                type="primary",
            )
        with right:
            st.image(strip, caption="Key Transition Frames", use_container_width=True)
            st.download_button(
                "Download Strip (PNG)",
                data=images_to_png_bytes(strip),
                file_name="pixelpersona_photo_morph_strip.png",
                mime="image/png",
                use_container_width=True,
            )
        return

    # Auto AI SLERP Morph
    st.session_state.setdefault("morph_seed_a", 45)
    st.session_state.setdefault("morph_seed_b", 104)

    b1, b2 = st.columns([1.4, 2.0])
    with b1:
        if st.button("✨ Generate New AI Morph", use_container_width=True, type="primary"):
            st.session_state.morph_seed_a = random.randint(1, 999_999)
            st.session_state.morph_seed_b = random.randint(1, 999_999)
            st.rerun()
    with b2:
        st.markdown(
            f"<div style='padding-top:0.45rem;color:#94a3b8;'>SLERP Transition: "
            f"<code>#{st.session_state.morph_seed_a}</code> → <code>#{st.session_state.morph_seed_b}</code></div>",
            unsafe_allow_html=True,
        )

    steps = 8
    fps = 8
    method = "slerp"
    with st.expander("Optional: Morph Seed & Frame Settings", expanded=False):
        s1, s2, s3 = st.columns(3)
        st.session_state.morph_seed_a = int(
            s1.number_input("Start Seed (A)", 0, 999_999, int(st.session_state.morph_seed_a))
        )
        st.session_state.morph_seed_b = int(
            s2.number_input("End Seed (B)", 0, 999_999, int(st.session_state.morph_seed_b))
        )
        steps = s3.slider("Frames", 4, 16, 8, 2)

    with st.spinner("Rendering spherical latent morph..."):
        res, alphas = engine.morph(
            seed_start=int(st.session_state.morph_seed_a),
            seed_end=int(st.session_state.morph_seed_b),
            steps=steps,
            method=method,
            truncation=truncation,
            upscale=1 if engine.image_size >= 256 else upscale,
            sharpen=sharpen,
        )
        gif_bytes = images_to_gif_bytes(res.images, fps=fps, boomerang=True)
        strip_img = images_to_grid(res.images, cols=min(4, len(res.images)), padding=4)

    left, right = st.columns([1, 1.5], gap="large")
    with left:
        st.image(gif_bytes, caption="Animated SLERP Morph Preview", use_container_width=True)
        st.download_button(
            label="Download Animated GIF",
            data=gif_bytes,
            file_name=f"pixelpersona_morph_{st.session_state.morph_seed_a}_to_{st.session_state.morph_seed_b}.gif",
            mime="image/gif",
            use_container_width=True,
            type="primary",
        )
        st.download_button(
            label="Download Frame Sheet (PNG)",
            data=images_to_png_bytes(strip_img),
            file_name="pixelpersona_morph_sheet.png",
            mime="image/png",
            use_container_width=True,
        )
    with right:
        st.markdown(f"##### Frame Progression ({steps} frames · {res.latency_ms:.0f} ms)")
        cols = st.columns(min(4, len(res.images)))
        for idx, (frame, alpha) in enumerate(zip(res.images, alphas)):
            cols[idx % len(cols)].image(frame, caption=f"α={alpha:.2f}", use_container_width=True)


def _render_ml_lab_tab(
    engine: FaceSynthesizer,
    truncation: float,
    upscale: int,
    sharpen: bool,
) -> None:
    st.subheader("ML Engineering Lab & Benchmarks")
    info = engine.model_info()

    c1, c2, c3, c4 = st.columns(4)
    arch_short = {
        "pgan_celebahq_256": "PGAN HD",
        "conditional_resgan_v2": "ResGAN v2",
        "legacy_dcgan_v1": "DCGAN v1",
    }.get(info["arch"], info["arch"])
    c1.metric("Engine", arch_short)
    c2.metric("Parameters", f"{info['num_parameters'] / 1e6:.2f}M")
    c3.metric("Resolution", f"{info['image_size']}×{info['image_size']}")
    c4.metric("Latent Dim", f"{info['latent_dim']}D")

    with st.expander("Latent Vector Arithmetic Lab (Face A − Face B + Face C)", expanded=False):
        st.session_state.setdefault("arith_a", 45)
        st.session_state.setdefault("arith_b", 12)
        st.session_state.setdefault("arith_c", 104)
        if st.button("Randomize Equation Seeds"):
            st.session_state.arith_a = random.randint(1, 999_999)
            st.session_state.arith_b = random.randint(1, 999_999)
            st.session_state.arith_c = random.randint(1, 999_999)
            st.rerun()

        with st.spinner("Computing latent vector analogy..."):
            out = engine.arithmetic(
                seed_a=int(st.session_state.arith_a),
                seed_b=int(st.session_state.arith_b),
                seed_c=int(st.session_state.arith_c),
                weight_b=0.7,
                weight_c=0.7,
                truncation=truncation,
                upscale=1 if engine.image_size >= 256 else upscale,
                sharpen=sharpen,
            )
        cols = st.columns([1, 0.25, 1, 0.25, 1, 0.25, 1])
        cols[0].image(out["a"], caption=f"A (#{st.session_state.arith_a})", use_container_width=True)
        cols[1].markdown('<div class="pp-eq-symbol">−</div>', unsafe_allow_html=True)
        cols[2].image(out["b"], caption=f"B (#{st.session_state.arith_b})", use_container_width=True)
        cols[3].markdown('<div class="pp-eq-symbol">+</div>', unsafe_allow_html=True)
        cols[4].image(out["c"], caption=f"C (#{st.session_state.arith_c})", use_container_width=True)
        cols[5].markdown('<div class="pp-eq-symbol">=</div>', unsafe_allow_html=True)
        cols[6].image(out["result"], caption="Result", use_container_width=True)

    st.markdown("##### Architecture Evolution (v1 Prototype → v2 Conditional → Studio HD)")
    st.table(
        [
            {
                "Engine": "Legacy DCGAN v1",
                "Resolution": "64×64",
                "Key Features": "Original 10-epoch Keras DCGAN losslessly converted to PyTorch + chroma artifact suppression",
            },
            {
                "Engine": "PixelPersona v2 Conditional ResGAN",
                "Resolution": "64×64 / 128×128",
                "Key Features": "Bilinear+Conv ResBlocks, FiLM 12-attribute control, Self-Attention, Spectral Norm, DiffAugment, EMA, FID (Colab GPU trainable)",
            },
            {
                "Engine": "Studio HD PGAN (Default)",
                "Resolution": "256×256 → 512×512",
                "Key Features": "Photorealistic CelebA-HQ Progressive GAN (512D PixelNorm + Equalized LR + EMA) for crisp, ready-to-use live synthesis",
            },
        ]
    )

    st.divider()
    st.markdown("##### Training Telemetry Viewer (`training_history.json`)")
    histories = _discover_training_histories(PROJECT_ROOT)
    uploaded_hist = st.file_uploader("Upload training_history.json from Colab", type=["json"])

    records = None
    if uploaded_hist is not None:
        records = json.loads(uploaded_hist.getvalue().decode("utf-8"))
    elif histories:
        selected_hist = st.selectbox(
            "Select Local Run", options=[str(p.relative_to(PROJECT_ROOT)) for p in histories]
        )
        records = json.loads((PROJECT_ROOT / selected_hist).read_text(encoding="utf-8"))

    if records:
        epochs = [r["epoch"] for r in records]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        axes[0].plot(epochs, [r["g_loss"] for r in records], label="Generator", color="#6366f1")
        axes[0].plot(epochs, [r["d_loss"] for r in records], label="Discriminator", color="#ec4899")
        axes[0].set_title("Adversarial Loss")
        axes[0].legend()
        axes[0].grid(alpha=0.25)

        axes[1].plot(epochs, [r["attr_loss"] for r in records], color="#14b8a6")
        axes[1].set_title("Attribute Loss")
        axes[1].grid(alpha=0.25)

        fids = [(r["epoch"], r["fid"]) for r in records if r.get("fid") is not None]
        if fids:
            axes[2].plot([e for e, _ in fids], [v for _, v in fids], marker="o", color="#f59e0b")
        axes[2].set_title("FID (lower is better)")
        axes[2].grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.caption(
            "Train your custom v2 Conditional model in `notebooks/PixelPersona_v2_Colab_Train.ipynb` "
            "and upload `training_history.json` here to inspect live loss & FID curves."
        )

    st.divider()
    st.caption(
        "**Responsible AI Notice:** Synthetic faces generated by PixelPersona AI do not depict real individuals. "
        "Uploaded photos are processed purely in-memory for the active session and are never persisted or uploaded externally."
    )


def run_studio() -> None:
    st.set_page_config(
        page_title="PixelPersona AI Studio",
        page_icon="🎭",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(STUDIO_CSS, unsafe_allow_html=True)

    engine, truncation, upscale, sharpen = _load_default_or_selected_engine()
    if engine is None:
        st.stop()

    _render_hero(engine)

    tab_photo, tab_gen, tab_morph, tab_lab = st.tabs(
        [
            "Photo → AI Persona",
            "AI Face Generator",
            "Face Morph GIF",
            "ML Lab & Benchmarks",
        ]
    )

    with tab_photo:
        _render_photo_to_persona_tab(engine, truncation)
    with tab_gen:
        _render_ai_generator_tab(engine, truncation, upscale, sharpen)
    with tab_morph:
        _render_morph_tab(engine, truncation, upscale, sharpen)
    with tab_lab:
        _render_ml_lab_tab(engine, truncation, upscale, sharpen)
