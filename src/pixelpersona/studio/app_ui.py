"""PixelPersona AI Studio — Canonical 478-Point AI Hybrid Face Mixer & Studio."""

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
from pixelpersona.inference.face_mixer import (
    align_face_canonical,
    create_ai_hybrid_persona,
    geometric_morph_sequence,
    mix_two_faces,
)
from pixelpersona.inference.persona_studio import generate_auto_personas
from pixelpersona.studio.styles import STUDIO_CSS

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STUDIO_HD_ID = "__studio_hd_256__"

# Visually curated CelebA-HQ 256x256 seeds verified for crisp symmetry & zero artifacts
MASCULINE_SEEDS: list[int] = [169, 84, 309, 156, 132]
FEMININE_SEEDS: list[int] = [23, 125, 173, 62, 141, 19]
BALANCED_SEEDS: list[int] = [169, 125, 309, 23, 84, 173, 156, 62]
CURATED_HD_SEEDS: list[int] = [132, 23, 169, 125, 173, 84, 19, 309, 62, 156]

HYBRID_LABELS: list[tuple[str, str]] = [
    ("AI Hybrid · Studio Smile", "Poisson-blended natural portrait"),
    ("AI Hybrid · Editorial Look", "Seamless lighting & jawline warp"),
    ("AI Hybrid · Dramatic Light", "Studio contour & skin match"),
    ("AI Hybrid · Classic Portrait", "478-landmark aligned hybrid"),
]

STYLE_SUBTITLES: dict[str, str] = {
    "Studio Magazine HD": "85mm portrait lighting · silky bokeh",
    "Golden Hour Cinema": "Warm sunset grade · subtle lens bloom",
    "Cyberpunk Split-Light": "Dual cyan/magenta rim · natural skin",
    "Anime Cel Portrait": "Clean illustrated planes · soft ink",
    "PixelPersona Retro": "Crisp 56×56 indie pixel avatar",
    "Editorial Noir": "Leica monochrome · rich S-curve",
}


@st.cache_resource(show_spinner="Loading photorealistic Studio HD (256×256) engine...")
def _load_studio_hd() -> FaceSynthesizer:
    return FaceSynthesizer.from_pretrained_hd()


@st.cache_resource(show_spinner="Loading generator checkpoint...")
def _load_checkpoint_engine(checkpoint_path: str) -> FaceSynthesizer:
    return FaceSynthesizer.from_checkpoint(checkpoint_path)


@st.cache_data(show_spinner=False)
def _cached_curated_face_bytes(seed: int, truncation: float = 0.68) -> bytes:
    engine = _load_studio_hd()
    res = engine.generate_single(seed=seed, truncation=truncation, upscale=2, sharpen=False)
    return images_to_png_bytes(res.images[0])


@st.cache_data(show_spinner=False)
def _cached_full_auto_pack(
    image_bytes: bytes,
    partner_seeds: tuple[int, ...],
    engine_arch: str,
    checkpoint_path: str,
) -> tuple[bool, bool, Image.Image, dict[str, Image.Image], dict[str, Image.Image], bytes]:
    """Canonically eye-align uploaded photo, fuse 4 Poisson-seamless AI hybrid faces,
    build a true geometric morph GIF, and render 6 crisp 512x512 stylized personas.
    """
    raw = Image.open(io.BytesIO(image_bytes))
    aligned_user, canonical_ok = align_face_canonical(raw, target_size=512)
    pack = generate_auto_personas(aligned_user, target_size=512)

    partner_images: list[Image.Image] = []
    if engine_arch == "pgan_celebahq_256":
        for s in partner_seeds:
            p_bytes = _cached_curated_face_bytes(s, 0.68)
            partner_images.append(Image.open(io.BytesIO(p_bytes)).convert("RGB"))
    else:
        eng = _load_checkpoint_engine(checkpoint_path)
        for s in partner_seeds:
            partner_images.append(
                eng.generate_single(seed=s, truncation=0.75, upscale=4, sharpen=True).images[0]
            )

    hybrids: dict[str, Image.Image] = {}
    any_landmarks = False
    for idx, p_img in enumerate(partner_images):
        title = HYBRID_LABELS[idx][0] if idx < len(HYBRID_LABELS) else f"AI Hybrid #{idx + 1}"
        mix_res = create_ai_hybrid_persona(
            aligned_user,
            p_img,
            mix_strength=0.44,
            target_size=512,
            user_already_aligned=True,
        )
        hybrids[title] = mix_res.image
        any_landmarks = any_landmarks or mix_res.landmarks_matched

    first_hybrid = next(iter(hybrids.values()))
    morph_frames, _ = geometric_morph_sequence(
        aligned_user,
        first_hybrid,
        steps=10,
        size=384,
        already_aligned=True,
    )
    gif_bytes = images_to_gif_bytes(morph_frames, fps=8, boomerang=True)
    return canonical_ok or pack.face_detected, any_landmarks, aligned_user, hybrids, pack.styles, gif_bytes


@st.cache_data(show_spinner=False)
def _cached_two_photo_mix(
    bytes_a: bytes,
    bytes_b: bytes,
) -> tuple[bool, Image.Image, Image.Image, dict[str, Image.Image], bytes, Image.Image]:
    """Canonically align 2 uploaded photos, create 3 mix ratios + true geometric morph GIF."""
    img_a = Image.open(io.BytesIO(bytes_a))
    img_b = Image.open(io.BytesIO(bytes_b))

    res_50 = mix_two_faces(img_a, img_b, alpha=0.50, target_size=512)
    res_30 = mix_two_faces(
        res_50.aligned_a, res_50.aligned_b, alpha=0.32, target_size=512, already_aligned=True
    )
    res_70 = mix_two_faces(
        res_50.aligned_a, res_50.aligned_b, alpha=0.68, target_size=512, already_aligned=True
    )

    frames, _ = geometric_morph_sequence(
        res_50.aligned_a, res_50.aligned_b, steps=10, size=384, already_aligned=True
    )
    gif_bytes = images_to_gif_bytes(frames, fps=8, boomerang=True)
    strip = images_to_grid(frames[::2], cols=5, padding=6)

    mixes = {
        "70% Photo A + 30% Photo B": res_30.image,
        "50% / 50% Balanced Mix": res_50.image,
        "30% Photo A + 70% Photo B": res_70.image,
    }
    return res_50.landmarks_matched, res_50.aligned_a, res_50.aligned_b, mixes, gif_bytes, strip


def _discover_training_histories(root: Path) -> list[Path]:
    return (
        sorted((root / "outputs").glob("**/training_history.json"))
        if (root / "outputs").exists()
        else []
    )


def _load_default_or_selected_engine() -> tuple[FaceSynthesizer | None, float, int, bool]:
    st.sidebar.markdown("## PixelPersona AI")
    st.sidebar.caption("Auto Studio defaults are active. Upload a photo to mix & create new faces automatically.")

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
    truncation = 0.68
    upscale = 2
    sharpen = False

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
            min_value=0.45,
            max_value=1.05,
            value=0.68,
            step=0.05,
        )
        upscale_choice = st.select_slider(
            "Output Upscaling",
            options=["1x Native", "2x HD", "4x Ultra"],
            value="2x HD",
        )
        upscale = int(upscale_choice[0])
        sharpen = st.toggle("Extra Sharpening", value=False)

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
        f"**Face Fusion:** `Eye-Aligned + Poisson`  \n"
        f"**Compute:** `{info['device'].upper()}`"
    )
    return engine, truncation, upscale, sharpen


def _render_hero(engine: FaceSynthesizer) -> None:
    info = engine.model_info()
    engine_tag = {
        "pgan_celebahq_256": "Studio HD · 256×256",
        "conditional_resgan_v2": f"ResGAN v2 · {info['num_attributes']} Attrs",
        "legacy_dcgan_v1": "Legacy v1 · Restored",
    }.get(info["arch"], info["arch"])
    st.markdown(
        f"""
        <div class="pp-hero">
            <div>
                <h1 class="pp-hero-title">PixelPersona AI</h1>
                <p class="pp-hero-sub">Upload 1 photo to automatically fuse your face with AI into 4 seamless realistic hybrid faces
                + 6 stylized studio personas, or mix any 2 photos with eye-aligned Poisson blending.</p>
            </div>
            <div class="pp-badges">
                <span class="pp-badge pp-badge-live"><span class="pp-dot"></span> Poisson Seamless Mixer</span>
                <span class="pp-badge">{engine_tag}</span>
                <span class="pp-badge">478-Point Eye Align</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_photo_to_persona_tab(engine: FaceSynthesizer, truncation: float) -> None:
    st.session_state.setdefault("tab1_nonce", 0)
    st.session_state.setdefault("tab1_cleared", False)
    st.session_state.setdefault("demo_idx", 0)
    st.session_state.setdefault("partner_offset", 0)
    st.session_state.setdefault("partner_vibe", "Balanced")

    up_col, btn_col1, btn_col2 = st.columns([2.1, 1.0, 0.9], gap="medium")
    with up_col:
        uploaded = st.file_uploader(
            "Upload 1 portrait photo (JPG, PNG, WebP) — auto-mixes with AI immediately",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"tab1_uploader_{st.session_state.tab1_nonce}",
            label_visibility="collapsed",
        )
    with btn_col1:
        if st.button("🔀 New AI Mixes", use_container_width=True):
            st.session_state.partner_offset = (st.session_state.partner_offset + 2) % len(
                CURATED_HD_SEEDS
            )
            st.session_state.tab1_cleared = False
            st.rerun()
    with btn_col2:
        if st.button("🗑️ Reset / Clear", use_container_width=True, key="btn_reset_tab1"):
            st.session_state.tab1_nonce += 1
            st.session_state.tab1_cleared = True
            st.session_state.pop("custom_sent_bytes", None)
            st.session_state.pop("custom_sent_label", None)
            st.rerun()

    # If user uploads a fresh photo after clicking Reset, automatically un-clear!
    if uploaded is not None:
        st.session_state.tab1_cleared = False

    # Lightweight 1-tap vibe selector (no sliders!)
    vibe_col, action_col = st.columns([2.1, 1.9], gap="medium")
    with vibe_col:
        vibe = st.radio(
            "AI Mix Partner Style",
            ["Balanced", "Masculine", "Feminine"],
            horizontal=True,
            key="partner_vibe",
            label_visibility="collapsed",
        )

    # Empty clean state right after clicking Reset / Clear
    if st.session_state.tab1_cleared and uploaded is None and "custom_sent_bytes" not in st.session_state:
        with action_col:
            if st.button("✨ Load Live Demo Face", use_container_width=True, type="primary"):
                st.session_state.tab1_cleared = False
                st.rerun()
        st.info(
            "Output cleared! **Drop any portrait photo above** to automatically generate 4 seamless AI hybrid faces, "
            "a geometric morph GIF, and 6 studio styles — or click **✨ Load Live Demo Face**."
        )
        return

    # Determine active source photo
    is_user_upload = False
    if uploaded is not None:
        active_bytes = uploaded.getvalue()
        source_name = Path(uploaded.name).stem
        is_user_upload = True
    elif "custom_sent_bytes" in st.session_state:
        active_bytes = st.session_state["custom_sent_bytes"]
        source_name = st.session_state.get("custom_sent_label", "ai_persona")
    else:
        demo_seed = CURATED_HD_SEEDS[st.session_state.demo_idx % len(CURATED_HD_SEEDS)]
        if engine.arch == "pgan_celebahq_256":
            active_bytes = _cached_curated_face_bytes(demo_seed, min(truncation, 0.68))
        else:
            res = engine.generate_single(
                seed=demo_seed, truncation=truncation, upscale=4, sharpen=True
            )
            active_bytes = images_to_png_bytes(res.images[0])
        source_name = f"demo_{demo_seed}"

    seed_bank = {
        "Masculine": MASCULINE_SEEDS,
        "Feminine": FEMININE_SEEDS,
        "Balanced": BALANCED_SEEDS,
    }[vibe]
    demo_seed_cur = CURATED_HD_SEEDS[st.session_state.demo_idx % len(CURATED_HD_SEEDS)]
    pool = [s for s in seed_bank if is_user_upload or s != demo_seed_cur] or seed_bank
    offset = int(st.session_state.partner_offset)
    partner_seeds = tuple(pool[(offset + i) % len(pool)] for i in range(4))

    with st.spinner("Leveling eyes with 478 landmarks, Poisson-fusing 4 AI hybrids & rendering 6 styles..."):
        face_ok, lm_ok, aligned_user, hybrids, styles, gif_bytes = _cached_full_auto_pack(
            active_bytes,
            partner_seeds,
            engine.arch,
            engine.checkpoint_path or "",
        )

    digest = hashlib.md5(active_bytes + str(partner_seeds).encode()).hexdigest()[:6]
    all_pack = {**hybrids, **styles}

    with action_col:
        st.download_button(
            label="Download All 10 Images (ZIP)",
            data=images_to_zip_bytes(all_pack),
            file_name=f"pixelpersona_{source_name}_{digest}.zip",
            mime="application/zip",
            use_container_width=True,
            type="primary",
        )

    # SECTION 1: 4 SEAMLESS POISSON AI HYBRID FACES
    status_text = (
        "Your uploaded face seamlessly fused with 4 AI studio portraits"
        if is_user_upload
        else "Live Demo — Upload your own photo above to automatically mix YOUR face with AI"
    )
    align_tag = (
        "Eye-Aligned + Poisson Seamless Fusion"
        if lm_ok
        else ("Face Framed" if face_ok else "Auto Framed")
    )
    st.markdown(
        f'<div class="pp-section-title">1. Your 4 Brand-New AI Hybrid Faces</div>'
        f'<div class="pp-section-sub">{status_text} · <strong>{align_tag}</strong> · 512×512 PNG</div>',
        unsafe_allow_html=True,
    )

    h_cols = st.columns(4, gap="medium")
    for idx, (title, h_img) in enumerate(hybrids.items()):
        sub = HYBRID_LABELS[idx][1] if idx < len(HYBRID_LABELS) else "Seamless AI Hybrid"
        with h_cols[idx]:
            with st.container(border=True):
                st.markdown(
                    f'<div class="pp-style-title">{title}</div>'
                    f'<div class="pp-style-desc">{sub}</div>',
                    unsafe_allow_html=True,
                )
                st.image(h_img, use_container_width=True)
                st.download_button(
                    "Download New Face (PNG)",
                    data=images_to_png_bytes(h_img),
                    file_name=f"{source_name}_hybrid_{idx + 1}.png",
                    mime="image/png",
                    use_container_width=True,
                    key=f"dl_hyb_{idx}_{digest}",
                )

    # SECTION 2: BEFORE -> GEOMETRIC MORPH -> FEATURED HYBRID
    st.markdown(
        '<div class="pp-section-title" style="margin-top:0.85rem;">2. Seamless Face Transformation Morph</div>'
        '<div class="pp-section-sub">Your eye-aligned photo smoothly morphing into your featured AI Hybrid.</div>',
        unsafe_allow_html=True,
    )
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        with st.container(border=True):
            st.markdown(
                '<div class="pp-style-title">Your Eye-Aligned Photo</div>'
                '<div class="pp-style-desc">Tilt-leveled · canonical scale · 512×512</div>',
                unsafe_allow_html=True,
            )
            st.image(aligned_user, use_container_width=True)
    with m2:
        with st.container(border=True):
            st.markdown(
                '<div class="pp-style-title">Live Geometric Morph GIF</div>'
                '<div class="pp-style-desc">478-landmark Delaunay triangle morph</div>',
                unsafe_allow_html=True,
            )
            st.image(gif_bytes, use_container_width=True)
            st.download_button(
                "Download Morph GIF",
                data=gif_bytes,
                file_name=f"{source_name}_ai_hybrid_morph.gif",
                mime="image/gif",
                use_container_width=True,
                key=f"dl_gif_{digest}",
            )
    with m3:
        first_name, first_img = next(iter(hybrids.items()))
        with st.container(border=True):
            st.markdown(
                f'<div class="pp-style-title">{first_name}</div>'
                '<div class="pp-style-desc">Featured brand-new mixed face</div>',
                unsafe_allow_html=True,
            )
            st.image(first_img, use_container_width=True)

    # SECTION 3: 6 STYLIZED STUDIO PROFILE PICTURES
    st.markdown(
        '<div class="pp-section-title" style="margin-top:0.85rem;">3. Your 6 Stylized Studio Profile Pictures</div>'
        '<div class="pp-section-sub">Instant editorial looks generated automatically from your aligned portrait.</div>',
        unsafe_allow_html=True,
    )

    style_items = list(styles.items())
    for row_start in range(0, len(style_items), 3):
        cols = st.columns(3, gap="medium")
        for col_idx, (name, img) in enumerate(style_items[row_start : row_start + 3]):
            with cols[col_idx]:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="pp-style-title">{name}</div>'
                        f'<div class="pp-style-desc">{STYLE_SUBTITLES.get(name, "512×512 Studio PNG")}</div>',
                        unsafe_allow_html=True,
                    )
                    st.image(img, use_container_width=True)
                    slug = name.lower().replace(" ", "_")
                    st.download_button(
                        "Download 512×512 PNG",
                        data=images_to_png_bytes(img),
                        file_name=f"{source_name}_{slug}.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_{slug}_{digest}",
                    )


def _render_morph_tab(
    engine: FaceSynthesizer,
    truncation: float,
    upscale: int,
    sharpen: bool,
) -> None:
    st.session_state.setdefault("tab2_nonce", 0)
    st.session_state.setdefault("tab2_demo_active", False)

    st.markdown(
        '<div class="pp-section-title">True 2-Photo Face Mixer & Morph Studio</div>'
        '<div class="pp-section-sub">Upload any 2 photos to create a brand-new mixed person with canonical eye alignment & landmark warping, or morph 2 AI faces via SLERP.</div>',
        unsafe_allow_html=True,
    )

    top_l, top_r = st.columns([2.6, 1.0], gap="medium")
    with top_l:
        morph_source = st.radio(
            "Mixer Mode",
            ["Mix 2 Uploaded Photos → New Person", "Auto AI Face Morph (SLERP)"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with top_r:
        if st.button("🗑️ Reset / Clear", use_container_width=True, key="btn_reset_tab2"):
            st.session_state.tab2_nonce += 1
            st.session_state.tab2_demo_active = False
            st.rerun()

    if morph_source == "Mix 2 Uploaded Photos → New Person":
        u1, u2 = st.columns(2, gap="medium")
        with u1:
            photo_a = st.file_uploader(
                "Upload Photo A (Person 1)",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"morph_up_a_{st.session_state.tab2_nonce}",
            )
        with u2:
            photo_b = st.file_uploader(
                "Upload Photo B (Person 2)",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"morph_up_b_{st.session_state.tab2_nonce}",
            )

        bytes_a: bytes | None = photo_a.getvalue() if photo_a is not None else None
        bytes_b: bytes | None = photo_b.getvalue() if photo_b is not None else None

        if bytes_a is None or bytes_b is None:
            if st.session_state.tab2_demo_active and engine.arch == "pgan_celebahq_256":
                bytes_a = _cached_curated_face_bytes(132, 0.68)
                bytes_b = _cached_curated_face_bytes(169, 0.68)
            else:
                info_c, demo_c = st.columns([2.6, 1.0], gap="medium")
                with info_c:
                    st.info(
                        "Upload **Photo A** and **Photo B** above — PixelPersona will level both faces by their eyes "
                        "and warp 478 landmarks to synthesize a **brand-new realistic mixed person** + morph GIF."
                    )
                with demo_c:
                    if st.button("✨ Try Demo 2-Photo Mix", use_container_width=True, type="primary"):
                        st.session_state.tab2_demo_active = True
                        st.rerun()
                return

        with st.spinner("Leveling eyes, warping 478 landmarks, and synthesizing brand-new mixed face..."):
            lm_ok, aligned_a, aligned_b, mixes, gif_bytes, _ = _cached_two_photo_mix(
                bytes_a, bytes_b
            )

        if lm_ok:
            st.success("478 facial landmarks aligned on both photos — seamless new mixed person created!")
        else:
            st.warning("Could not detect clear frontal landmarks on one photo — used smooth studio blend fallback.")

        eq1, eq2, eq3 = st.columns(3, gap="medium")
        with eq1:
            with st.container(border=True):
                st.markdown('<div class="pp-style-title">Photo A (Eye-Aligned)</div>', unsafe_allow_html=True)
                st.image(aligned_a, use_container_width=True)
        with eq2:
            with st.container(border=True):
                st.markdown('<div class="pp-style-title">Photo B (Eye-Aligned)</div>', unsafe_allow_html=True)
                st.image(aligned_b, use_container_width=True)
        with eq3:
            mixed_50 = mixes["50% / 50% Balanced Mix"]
            with st.container(border=True):
                st.markdown(
                    '<div class="pp-style-title">✨ Brand-New Mixed Face (50/50)</div>',
                    unsafe_allow_html=True,
                )
                st.image(mixed_50, use_container_width=True)
                st.download_button(
                    "Download Mixed Face (PNG)",
                    data=images_to_png_bytes(mixed_50),
                    file_name="pixelpersona_mixed_50_50.png",
                    mime="image/png",
                    use_container_width=True,
                    type="primary",
                )

        st.markdown(
            '<div class="pp-section-title" style="margin-top:0.75rem;">Mix Ratios & True Geometric Morph GIF</div>',
            unsafe_allow_html=True,
        )
        v_cols = st.columns(4, gap="medium")
        for idx, (label, m_img) in enumerate(mixes.items()):
            with v_cols[idx]:
                with st.container(border=True):
                    st.markdown(f'<div class="pp-style-title">{label}</div>', unsafe_allow_html=True)
                    st.image(m_img, use_container_width=True)
                    st.download_button(
                        "Download PNG",
                        data=images_to_png_bytes(m_img),
                        file_name=f"pixelpersona_mix_{idx + 1}.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_2mix_{idx}_{st.session_state.tab2_nonce}",
                    )
        with v_cols[3]:
            with st.container(border=True):
                st.markdown('<div class="pp-style-title">Geometric Morph GIF</div>', unsafe_allow_html=True)
                st.image(gif_bytes, use_container_width=True)
                st.download_button(
                    "Download GIF",
                    data=gif_bytes,
                    file_name="pixelpersona_2photo_morph.gif",
                    mime="image/gif",
                    use_container_width=True,
                    type="primary",
                )
        return

    # Auto AI SLERP Morph
    st.session_state.setdefault("morph_pair_idx", 0)
    st.session_state.setdefault("morph_seed_a", CURATED_HD_SEEDS[0])
    st.session_state.setdefault("morph_seed_b", CURATED_HD_SEEDS[1])

    b1, b2 = st.columns([1.2, 2.2])
    with b1:
        if st.button("✨ Generate New AI Morph", use_container_width=True, type="primary"):
            st.session_state.morph_pair_idx = (st.session_state.morph_pair_idx + 1) % (
                len(CURATED_HD_SEEDS) - 1
            )
            idx = st.session_state.morph_pair_idx
            st.session_state.morph_seed_a = CURATED_HD_SEEDS[idx]
            st.session_state.morph_seed_b = CURATED_HD_SEEDS[(idx + 1) % len(CURATED_HD_SEEDS)]
            st.rerun()
    with b2:
        st.markdown(
            f"<div style='padding-top:0.5rem;color:#94a3b8;'>Active SLERP Transition: "
            f"<code>#{st.session_state.morph_seed_a}</code> → <code>#{st.session_state.morph_seed_b}</code></div>",
            unsafe_allow_html=True,
        )

    steps = 8
    with st.expander("Optional: Customize Morph Seeds & Frame Count", expanded=False):
        s1, s2, s3 = st.columns(3)
        st.session_state.morph_seed_a = int(
            s1.number_input("Start Seed (A)", 0, 999_999, int(st.session_state.morph_seed_a))
        )
        st.session_state.morph_seed_b = int(
            s2.number_input("End Seed (B)", 0, 999_999, int(st.session_state.morph_seed_b))
        )
        steps = s3.slider("Frames", 4, 14, 8, 2)

    with st.spinner("Rendering spherical latent morph..."):
        res, alphas = engine.morph(
            seed_start=int(st.session_state.morph_seed_a),
            seed_end=int(st.session_state.morph_seed_b),
            steps=steps,
            method="slerp",
            truncation=truncation,
            upscale=1 if engine.image_size >= 256 else upscale,
            sharpen=sharpen,
        )
        gif_bytes = images_to_gif_bytes(res.images, fps=8, boomerang=True)
        strip_img = images_to_grid(res.images, cols=min(4, len(res.images)), padding=6)

    left, right = st.columns([1, 1.55], gap="large")
    with left:
        with st.container(border=True):
            st.markdown(
                '<div class="pp-style-title">Animated SLERP Morph</div>'
                '<div class="pp-style-desc">Seamless hypersphere interpolation · boomerang loop</div>',
                unsafe_allow_html=True,
            )
            st.image(gif_bytes, use_container_width=True)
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
        with st.container(border=True):
            st.markdown(
                f'<div class="pp-style-title">Key Transition Frames ({steps} steps · {res.latency_ms:.0f} ms)</div>'
                '<div class="pp-style-desc">Every midpoint preserves crisp facial geometry and lighting</div>',
                unsafe_allow_html=True,
            )
            cols = st.columns(min(4, len(res.images)))
            for idx, (frame, alpha) in enumerate(zip(res.images, alphas)):
                cols[idx % len(cols)].image(frame, caption=f"α={alpha:.2f}", use_container_width=True)


def _render_ai_generator_tab(
    engine: FaceSynthesizer,
    truncation: float,
    upscale: int,
    sharpen: bool,
) -> None:
    st.session_state.setdefault("gen_curated_idx", 0)
    st.session_state.setdefault("gen_seed", CURATED_HD_SEEDS[0])
    st.session_state.setdefault("gen_mode", "Single Portrait")
    for idx in range(4):
        st.session_state.setdefault(f"latent_z_{idx}", 0.0)

    st.markdown(
        '<div class="pp-section-title">Photorealistic AI Portrait Generator</div>'
        '<div class="pp-section-sub">Synthesize brand-new, high-resolution synthetic faces from scratch in one click.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns([1.2, 1.1, 1.3, 0.8], gap="medium")
    with c1:
        if st.button("✨ Generate Next HD Face", use_container_width=True, type="primary"):
            st.session_state.gen_curated_idx = (st.session_state.gen_curated_idx + 1) % len(
                CURATED_HD_SEEDS
            )
            st.session_state.gen_seed = CURATED_HD_SEEDS[st.session_state.gen_curated_idx]
            st.rerun()
    with c2:
        if st.button("🎲 Wildcard Seed", use_container_width=True):
            st.session_state.gen_seed = random.randint(1, 999_999)
            st.rerun()
    with c3:
        mode = st.radio(
            "View Mode",
            ["Single Portrait", "4-Face Studio Grid"],
            horizontal=True,
            label_visibility="collapsed",
            key="gen_mode",
        )
    with c4:
        if st.button("🔄 Reset", use_container_width=True, key="btn_reset_gen"):
            st.session_state.gen_curated_idx = 0
            st.session_state.gen_seed = CURATED_HD_SEEDS[0]
            for idx in range(4):
                st.session_state[f"latent_z_{idx}"] = 0.0
            st.rerun()

    overrides: dict[int, float] = {}
    attr_values: dict[str, float] | None = None

    with st.expander("Optional: Custom Seed, Latent Directions & Attribute Controls", expanded=False):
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
        with st.spinner("Synthesizing crisp studio portrait..."):
            result = engine.generate_single(
                seed=seed,
                truncation=truncation,
                latent_overrides=overrides,
                attr_values=attr_values,
                upscale=upscale,
                sharpen=sharpen,
            )
        face = result.images[0]

        p_col, info_col = st.columns([1.15, 1.0], gap="large")
        with p_col:
            with st.container(border=True):
                st.image(face, use_container_width=True)
        with info_col:
            with st.container(border=True):
                st.markdown(
                    f'<div class="pp-style-title">AI Persona #{seed}</div>'
                    f'<div class="pp-style-desc">100% synthetic neural portrait · {result.resolution}×{result.resolution}px</div>',
                    unsafe_allow_html=True,
                )
                m1, m2 = st.columns(2)
                m1.metric("Resolution", f"{result.resolution}px")
                m2.metric("Render Time", f"{result.latency_ms:.0f} ms")
                st.write("")
                st.download_button(
                    label="Download HD Portrait (PNG)",
                    data=images_to_png_bytes(face),
                    file_name=f"pixelpersona_ai_seed{seed}_{result.resolution}px.png",
                    mime="image/png",
                    use_container_width=True,
                    type="primary",
                )
                if st.button("✨ Mix This Face into 4 AI Hybrids", use_container_width=True):
                    st.session_state["custom_sent_bytes"] = images_to_png_bytes(face)
                    st.session_state["custom_sent_label"] = f"ai_seed_{seed}"
                    st.session_state.tab1_cleared = False
                    st.success("Sent! Open the **Photo → AI Hybrid** tab to see all 4 hybrids & 6 styles.")
    else:
        start_idx = st.session_state.gen_curated_idx
        batch_seeds = [
            CURATED_HD_SEEDS[(start_idx + i) % len(CURATED_HD_SEEDS)] for i in range(4)
        ]
        with st.spinner("Synthesizing 4-face studio collection..."):
            imgs = [
                engine.generate_single(
                    seed=s,
                    truncation=truncation,
                    attr_values=attr_values,
                    upscale=1 if engine.image_size >= 256 else upscale,
                    sharpen=sharpen,
                ).images[0]
                for s in batch_seeds
            ]
        cols = st.columns(4, gap="medium")
        for idx, (s, img) in enumerate(zip(batch_seeds, imgs)):
            with cols[idx]:
                with st.container(border=True):
                    st.image(img, use_container_width=True)
                    st.caption(f"Persona #{s}")

        sheet = images_to_grid(imgs, cols=4, padding=8)
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download 4-Face Strip (PNG)",
            data=images_to_png_bytes(sheet),
            file_name="pixelpersona_studio_strip.png",
            mime="image/png",
            use_container_width=True,
            type="primary",
        )
        dl2.download_button(
            "Download All 4 Faces (ZIP)",
            data=images_to_zip_bytes(imgs, prefix="pixelpersona"),
            file_name="pixelpersona_4pack.zip",
            mime="application/zip",
            use_container_width=True,
        )


def _render_ml_lab_tab(
    engine: FaceSynthesizer,
    truncation: float,
    upscale: int,
    sharpen: bool,
) -> None:
    st.markdown(
        '<div class="pp-section-title">ML Architecture & Training Telemetry</div>'
        '<div class="pp-section-sub">Deep-learning architecture specs, latent vector arithmetic, and Colab training metrics.</div>',
        unsafe_allow_html=True,
    )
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

    with st.expander("Interactive Latent Vector Arithmetic (Face A − Face B + Face C)", expanded=False):
        st.session_state.setdefault("arith_a", CURATED_HD_SEEDS[0])
        st.session_state.setdefault("arith_b", CURATED_HD_SEEDS[1])
        st.session_state.setdefault("arith_c", CURATED_HD_SEEDS[2])
        if st.button("Shuffle Equation Faces"):
            sample_three = random.sample(CURATED_HD_SEEDS, 3)
            st.session_state.arith_a, st.session_state.arith_b, st.session_state.arith_c = sample_three
            st.rerun()

        with st.spinner("Computing norm-preserving latent analogy..."):
            out = engine.arithmetic(
                seed_a=int(st.session_state.arith_a),
                seed_b=int(st.session_state.arith_b),
                seed_c=int(st.session_state.arith_c),
                weight_b=0.65,
                weight_c=0.65,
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
        cols[6].image(out["result"], caption="Synthesized Result", use_container_width=True)

    st.markdown("##### Architecture Evolution (v1 Prototype → v2 Conditional → Studio HD + Poisson Mixer)")
    st.table(
        [
            {
                "Engine": "Legacy DCGAN v1",
                "Resolution": "64×64",
                "Key Features": "Original 10-epoch Keras DCGAN losslessly converted to PyTorch + YCrCb artifact suppression",
            },
            {
                "Engine": "PixelPersona v2 Conditional ResGAN",
                "Resolution": "64×64 / 128×128",
                "Key Features": "Bilinear+Conv ResBlocks, FiLM 12-attribute control, Self-Attention, Spectral Norm, DiffAugment, EMA, FID (Colab GPU trainable)",
            },
            {
                "Engine": "Studio HD PGAN + Canonical Poisson Mixer",
                "Resolution": "256×256 → 512×512",
                "Key Features": "CelebA-HQ Progressive GAN + 478-landmark canonical eye alignment, Delaunay warping, LAB lighting match & OpenCV Poisson seamless cloning",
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
        "**Responsible AI & Privacy:** Uploaded photos are processed strictly in-memory for the active session "
        "and are never stored. All generated AI portraits are 100% synthetic and do not depict real individuals."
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

    tab_photo, tab_morph, tab_gen, tab_lab = st.tabs(
        [
            "Photo → AI Hybrid",
            "Mix 2 Photos & Morph",
            "AI Face Generator",
            "ML Lab & Benchmarks",
        ]
    )

    with tab_photo:
        _render_photo_to_persona_tab(engine, truncation)
    with tab_morph:
        _render_morph_tab(engine, truncation, upscale, sharpen)
    with tab_gen:
        _render_ai_generator_tab(engine, truncation, upscale, sharpen)
    with tab_lab:
        _render_ml_lab_tab(engine, truncation, upscale, sharpen)
