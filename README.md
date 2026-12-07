# PixelPersona AI — Photorealistic Face Synthesis & Auto Persona Studio

**PixelPersona AI** is a zero-friction generative face studio and modular PyTorch GAN framework built on **CelebA / CelebA-HQ**.

Upload **1 portrait photo** to automatically fuse your face with AI into **4 brand-new realistic hybrid faces** (using 478-point facial landmark warping + LAB lighting harmonization), **6 crisp 512×512 stylized personas**, and a **true geometric morph GIF**—with zero manual sliders required. Or upload **2 photos** to mix them into a brand-new person, or synthesize fresh **256×256 → 512×512 photorealistic AI faces** in one click, backed by a full custom **Conditional ResNet-GAN v2** training pipeline.

---

## Studio Screenshots & Visual Showcase

### 1-Photo → 4 Brand-New Realistic AI Hybrid Faces (478-Point Landmark Delaunay Warping)
Upload 1 photo (left) and PixelPersona automatically aligns eyes, nose, lips, and jawline with 4 distinct AI faces to create 4 crisp, ghost-free brand-new hybrid faces:

![Automatic 1-Photo AI Hybrid Face Mixer](assets/screenshots/ai_hybrid_mixer.png)

### Zero-Friction Photo → AI Persona Studio (Live UI)
Upload any portrait (or explore the instant live showcase) and PixelPersona automatically detects the face, frames it at `512×512`, renders 6 studio styles, and creates an animated morph GIF with 1-click ZIP/PNG/GIF downloads:

![PixelPersona AI Studio — Automatic Photo to Persona UI](assets/screenshots/studio_photo_to_persona.png)

### Automatic 6-Style Persona Pack (Studio Magazine HD · Golden Hour Cinema · Cyberpunk Split-Light · Anime Cel Portrait · PixelPersona Retro · Editorial Noir)
![Automatic 6-Style Persona Showcase](assets/screenshots/auto_persona_styles.png)

### Studio HD 256×256 Photorealistic AI Face Gallery
![Studio HD 256x256 Generated Faces](assets/screenshots/studio_hd_gallery.png)

### Smooth Spherical Latent Morphing (SLERP)
![SLERP Face Morphing Strip](assets/screenshots/slerp_morph_strip.png)

### Architecture Telemetry & Engineering Benchmarks UI
![Model Architecture & Benchmarks UI](assets/screenshots/studio_benchmarks.png)

---

## Key Capabilities & Engineering Upgrades

| Engine / Feature | Resolution | Highlights |
|---|---|---|
| **Auto Photo → Persona Studio** *(Default)* | `512×512` | EXIF-safe OpenCV face detection, 85mm studio bokeh, 6 automatic styles (`Studio Magazine HD`, `Golden Hour Cinema`, `Cyberpunk Split-Light`, `Anime Cel Portrait`, `PixelPersona Retro`, `Editorial Noir`), animated morph GIF, 1-click ZIP export |
| **Studio HD PGAN Engine** *(Default AI Generator)* | `256×256 → 512×512` | Photorealistic CelebA-HQ Progressive GAN (`512D` latent, PixelNorm, Equalized LR, EMA weights) — razor-sharp, artifact-free faces out of the box |
| **PixelPersona v2 Conditional ResGAN** *(Trainable)* | `64×64` / `128×128` | Artifact-free Bilinear+Conv ResBlocks, FiLM Conditional BatchNorm (`12` CelebA attributes), SAGAN Self-Attention (`32×32`), Spectral Norm, Hinge Loss, DiffAugment, EMA, Inception-V3 FID |
| **Legacy DCGAN v1** *(Backward-Compatible)* | `64×64` | Original 10-epoch Keras generator losslessly converted to PyTorch (`models/legacy_dcgan64.pt`, **7 ms/face** on CPU) with YCrCb chroma-artifact restoration |

---

## Architecture Overview

```mermaid
flowchart LR
    UP["Uploaded Photo\n(JPG / PNG / WebP)"] --> ALIGN["Auto EXIF + OpenCV\nFace Align (512×512)"]
    ALIGN --> PACK["6 Automatic Studio Personas\n+ Smooth Morph GIF + ZIP"]

    Z["Latent z ~ N(0, I)\n(Truncation ψ + SLERP)"] --> HD["Studio HD PGAN\n(CelebA-HQ 256×256 EMA)"]
    Z --> V2["ConditionalResGenerator v2\n(FiLM 12 Attrs + Self-Attention)"]
    HD --> UI["PixelPersona Streamlit Studio\n(Zero-Friction Default + Advanced Lab)"]
    V2 --> UI
    PACK --> UI
```

---

## Project Structure

```text
pixelpersona-ai/
├── app.py                                   # Streamlit Studio entrypoint (`streamlit run app.py`)
├── .streamlit/config.toml                   # Dark editorial Studio theme
├── assets/screenshots/                      # Live Studio screenshots & HD output showcases
├── configs/
│   ├── dcgan_v2_64.yaml                     # Conditional ResGAN v2 (64×64) training config
│   └── dcgan_v2_128.yaml                    # High-res Conditional ResGAN v2 (128×128) config
├── models/
│   └── legacy_dcgan64.pt                    # Losslessly converted PyTorch weights from v1 .keras
├── notebooks/
│   └── PixelPersona_v2_Colab_Train.ipynb    # 1-click Google Colab / Kaggle T4 GPU training notebook
├── scripts/
│   ├── train.py                             # CLI training script (CelebA or --synthetic smoke test)
│   ├── evaluate.py                          # Inference latency & Inception-V3 FID benchmark CLI
│   ├── generate.py                          # CLI face grid & SLERP morphing GIF generator
│   └── convert_keras_to_pt.py               # Lossless .keras -> PyTorch .pt converter
├── src/pixelpersona/
│   ├── config.py                            # Typed configs & 12 CelebA attribute presets
│   ├── models/
│   │   ├── pgan_hq.py                       # Standalone PyTorch 2.x CelebA-HQ 256×256 PGAN
│   │   ├── conditional_gan.py               # ConditionalResGenerator, ProjectionDiscriminator, SelfAttention, FiLM
│   │   ├── ema.py                           # Exponential Moving Average (EMA) generator wrapper
│   │   └── legacy_dcgan.py                  # Exact PyTorch replica & loader for v1 Keras DCGAN
│   ├── training/
│   │   ├── dataset.py                       # CelebA center-crop (148×148) + attribute loader
│   │   ├── augment.py                       # Differentiable Augmentation (DiffAugment)
│   │   ├── losses.py                        # Hinge loss, label-smoothed BCE, attribute loss, R1 penalty
│   │   ├── metrics.py                       # Inception-V3 FID calculator & JSON TrainingHistory
│   │   └── trainer.py                       # AMP mixed-precision GANTrainer with checkpointing
│   ├── inference/
│   │   ├── persona_studio.py                # Auto face alignment, 6 crisp 512×512 styles, artifact restoration
│   │   ├── latent.py                        # Truncated sampling, SLERP/LERP, latent vector arithmetic
│   │   └── engine.py                        # Unified FaceSynthesizer (Studio HD, v2 & v1 auto-detection)
│   └── studio/
│       ├── app_ui.py                        # Zero-friction multi-tab Streamlit Studio UI
│       └── styles.py                        # Custom Studio dark CSS
├── tests/                                   # Automated pytest unit & integration suite (13 tests)
├── CelebA_GANs_DL.ipynb                     # Archived v1 notebook (cleaned of outputs & credentials)
├── generator_model_final.keras              # Original v1 Keras weights
├── pyproject.toml
└── requirements.txt
```

---

## Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Sagar9576/pixelpersona-ai.git
cd pixelpersona-ai
pip install -r requirements.txt
pip install -e . --no-deps
```

### 2. Launch the Streamlit Studio
```bash
streamlit run app.py
```
The Studio starts immediately in **Auto Studio Mode** (`Studio HD 256×256` downloads & caches automatically on first run; falls back seamlessly to `models/legacy_dcgan64.pt` if offline). Everyday users can simply upload a photo or click **Generate** with zero configuration, while developers can expand **Advanced Studio Settings** in the sidebar to switch engines or load custom v2 `.pt` checkpoints.

---

## Training Custom PixelPersona v2 (Conditional ResGAN)

### Option A — Free Google Colab / Kaggle GPU (Recommended for full CelebA)
Open [`notebooks/PixelPersona_v2_Colab_Train.ipynb`](notebooks/PixelPersona_v2_Colab_Train.ipynb) on a **T4 / L4 / A100 GPU**:
1. Add `KAGGLE_USERNAME` and `KAGGLE_KEY` in **Colab Secrets** (never hardcode keys in cells).
2. Run all cells — mixed precision (`FP16`) + `DataLoader` trains **50 epochs of 64×64** in ~25–35 minutes on a T4 GPU, saving checkpoints and `training_history.json` to Google Drive.
3. Drop `pixelpersona_v2_best.pt` into `models/` (or upload it inside **Advanced Studio Settings**) to unlock all **12 CelebA attribute sliders**.

### Option B — Local CLI Training, Generation & Tests
```bash
# Run automated test suite (13 unit & integration tests)
python -m pytest -v

# Quick local CPU training smoke test (verifies AMP/CPU loop, EMA, FID, checkpoint export)
python scripts/train.py --config configs/dcgan_v2_64.yaml --synthetic --epochs 2 --batch-size 8

# Full CelebA GPU training
python scripts/train.py \
  --config configs/dcgan_v2_64.yaml \
  --data-dir /path/to/celeba \
  --epochs 50 \
  --export-model models/pixelpersona_v2_64.pt

# CLI generation & latency benchmark
python scripts/generate.py --checkpoint models/legacy_dcgan64.pt --mode morph --seed 12 --seed-end 87 --output outputs/morph.gif
python scripts/evaluate.py --checkpoint models/legacy_dcgan64.pt
```

---

## Tech Stack

| Layer | Technologies & Tools | Role in PixelPersona AI |
|---|---|---|
| **Language & Runtime** | **Python 3.10+** (`pyproject.toml`, `dataclasses`, type hints) | Core modular package (`src/pixelpersona`), CLI scripts, and Streamlit app |
| **Deep Learning & Generative AI** | **PyTorch 2.x**, **TorchVision** | Studio HD CelebA-HQ `256×256` Progressive GAN (`PixelNorm`, Equalized LR, EMA), custom `ConditionalResGenerator` + `ProjectionDiscriminator` (`FiLM` Conditional BatchNorm, SAGAN Self-Attention, Spectral Normalization, Hinge Loss, DiffAugment, FP16 AMP), and Inception-V3 FID evaluation |
| **Legacy Model Interoperability** | **h5py**, **ZIP/HDF5 weight parser** | Lossless conversion of the original Keras 3 `.keras` DCGAN (`generator_model_final.keras`) into native PyTorch `.pt` without requiring TensorFlow at runtime |
| **Computer Vision & Face Mixing** | **MediaPipe (`FaceLandmarker` 478-pt)**, **OpenCV (`opencv-python-headless`)**, **SciPy (`Delaunay`)**, **Pillow (PIL)**, **NumPy** | 478-point facial landmark detection, Delaunay triangle affine warping, LAB skin/lighting harmonization, ghost-free face fusion, geometric morph GIFs, EXIF-safe Haar face framing, 6 studio styles, and Fréchet Distance (`scipy.linalg.sqrtm`) |
| **Interactive Web Studio (Frontend)** | **Streamlit**, **Custom Dark Glassmorphic CSS**, **Matplotlib** | Zero-friction multi-tab Studio UI (Auto Photo → 6 Personas, 1-Click HD Generator, SLERP Morph GIF, Latent Arithmetic, live loss & FID curve viewer) |
| **Configuration, Experiment Tracking & Training** | **PyYAML**, **tqdm**, **JSON**, **Google Colab / Kaggle GPU** | YAML experiment configs (`64×64` & `128×128`), training progress bars, `training_history.json` telemetry, and 1-click Colab T4 GPU notebook with Colab Secrets |
| **Testing & Quality** | **pytest** | 14 automated unit & integration tests covering model architectures, EMA, SLERP math, training smoke tests, 478-point face mixing, geometric morphing, and auto photo-to-persona pipelines |

---

## Responsible AI & Privacy Notice

- **In-Memory Processing:** Uploaded photos are processed purely in-memory during the active Streamlit session and are never stored or transmitted to third-party services.
- **Synthetic Portraits:** All AI-generated faces are synthetic samples from learned generative distributions over CelebA / CelebA-HQ and do not depict real individuals.
- **Intended Use:** Creative portrait stylization, education, research, and interactive exploration of generative latent spaces.
