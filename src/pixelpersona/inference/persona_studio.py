"""Automatic zero-friction Photo-to-Persona alignment, studio enhancement,
cinematic stylization, and GAN artifact suppression for PixelPersona AI Studio.

Every transformation runs automatically with magazine-grade studio defaults so
any uploaded portrait immediately yields 6 crisp 512x512 personas in under 1 second.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


@dataclass
class AutoPersonaPack:
    """Bundle of crisp 512x512 studio personas generated automatically from a photo."""

    aligned_original: Image.Image
    face_detected: bool
    styles: dict[str, Image.Image]


_FACE_CASCADE: cv2.CascadeClassifier | None = None


def _get_face_cascade() -> cv2.CascadeClassifier | None:
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if xml.is_file():
            clf = cv2.CascadeClassifier(str(xml))
            if not clf.empty():
                _FACE_CASCADE = clf
    return _FACE_CASCADE


def auto_align_face(
    image: Image.Image,
    target_size: int = 512,
) -> tuple[Image.Image, bool]:
    """Fix EXIF rotation, detect the primary face, and frame a clean square portrait."""
    img = ImageOps.exif_transpose(image).convert("RGB")
    w, h = img.size
    rgb = np.asarray(img)

    cascade = _get_face_cascade()
    face_detected = False
    crop_box = None

    if cascade is not None:
        scale = min(1.0, 800.0 / max(w, h))
        small = (
            cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))))
            if scale < 1.0
            else rgb
        )
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40),
        )
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            fx, fy, fw, fh = (
                int(fx / scale),
                int(fy / scale),
                int(fw / scale),
                int(fh / scale),
            )
            cx = fx + fw * 0.5
            cy = fy + fh * 0.45
            side = int(max(fw, fh) * 2.15)
            side = min(side, min(w, h))
            x1 = int(np.clip(cx - side / 2, 0, w - side))
            y1 = int(np.clip(cy - side / 2, 0, h - side))
            crop_box = (x1, y1, x1 + side, y1 + side)
            face_detected = True

    if crop_box is None:
        side = min(w, h)
        x1 = (w - side) // 2
        y1 = max(0, int((h - side) * 0.35))
        crop_box = (x1, y1, x1 + side, y1 + side)

    cropped = img.crop(crop_box)
    aligned = cropped.resize((target_size, target_size), Image.Resampling.LANCZOS)
    return aligned, face_detected


def _radial_mask(h: int, w: int, rx: float = 0.40, ry: float = 0.46) -> np.ndarray:
    """Smooth elliptical portrait mask (0 in center face, 1 at outer background edges)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = ((xx - w * 0.5) / (w * rx)) ** 2 + ((yy - h * 0.47) / (h * ry)) ** 2
    mask = np.clip((dist - 0.55) / 0.90, 0.0, 1.0)
    return cv2.GaussianBlur(mask, (0, 0), sigmaX=max(5.0, w * 0.035))[..., None]


def _studio_magazine_hd(img: Image.Image) -> Image.Image:
    """Flawless 85mm studio portrait: balanced skin tone, silky bokeh, clean catchlights."""
    rgb = np.asarray(img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # 1. Gentle LAB tone balancing (fresh, never harsh)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    l_clean = cv2.addWeighted(l_ch, 0.72, l_eq, 0.28, 0)
    balanced = cv2.cvtColor(cv2.merge([l_clean, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # 2. Silky skin-preserving polish (retains eye & hair sharpness)
    soft_skin = cv2.bilateralFilter(balanced, d=7, sigmaColor=30, sigmaSpace=30)
    polished = cv2.addWeighted(balanced, 0.55, soft_skin, 0.45, 0)

    # 3. Creamy portrait depth-of-field bokeh + delicate studio vignette
    h, w = polished.shape[:2]
    bg_blur = cv2.GaussianBlur(polished, (0, 0), sigmaX=11.0)
    mask = _radial_mask(h, w)
    bokeh = polished.astype(np.float32) * (1.0 - 0.62 * mask) + bg_blur.astype(np.float32) * (0.62 * mask)
    vignette = 1.0 - 0.16 * mask
    final_bgr = np.clip(bokeh * vignette, 0, 255).astype(np.uint8)

    out = Image.fromarray(cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB))
    out = ImageEnhance.Color(out).enhance(1.07)
    out = ImageEnhance.Contrast(out).enhance(1.04)
    out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=65, threshold=4))
    return out


def _golden_hour_cinema(img: Image.Image) -> Image.Image:
    """Warm cinematic sunset color grade with delicate dreamy lens glow."""
    rgb = np.asarray(img).astype(np.float32) / 255.0
    h, w = rgb.shape[:2]

    # Split-tone film grade: warm golden highlights + rich cool slate shadows
    lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])[..., None]
    warm_tint = np.array([1.09, 1.01, 0.90], dtype=np.float32)
    cool_shadow = np.array([0.93, 0.96, 1.05], dtype=np.float32)
    graded = rgb * (cool_shadow * (1.0 - lum) + warm_tint * lum)

    # Soft directional sunset sun-flare from top-right corner
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    flare = np.exp(-(((xx - w * 0.88) / (w * 0.55)) ** 2 + ((yy - h * 0.12) / (h * 0.55)) ** 2))[..., None]
    sun_color = np.array([1.0, 0.72, 0.40], dtype=np.float32)
    graded = graded + 0.16 * flare * sun_color

    # Subtle dreamy Orton highlight bloom
    bloom = cv2.GaussianBlur(graded, (0, 0), sigmaX=max(6.0, w * 0.025))
    cinema = np.clip(graded * 0.86 + bloom * 0.14, 0.0, 1.0)

    out = Image.fromarray((cinema * 255).round().astype(np.uint8))
    out = ImageEnhance.Contrast(out).enhance(1.08)
    out = ImageEnhance.Color(out).enhance(1.12)
    return out


def _cyberpunk_split_light(img: Image.Image) -> Image.Image:
    """Modern editorial dual-source cyan/magenta rim lighting preserving natural face detail."""
    rgb = np.asarray(img).astype(np.float32) / 255.0
    h, w = rgb.shape[:2]

    # Cool cinema base contrast (deep midnight shadows, clean highlights)
    base = np.clip((rgb - 0.5) * 1.16 + 0.48, 0.0, 1.0)
    lum = (0.299 * base[..., 0] + 0.587 * base[..., 1] + 0.114 * base[..., 2])[..., None]

    # Directional split light: electric cyan from left, neon magenta/rose from right
    x_grad = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    cyan = np.array([0.08, 0.85, 0.98], dtype=np.float32)
    magenta = np.array([0.96, 0.22, 0.68], dtype=np.float32)
    rim_color = (1.0 - x_grad) * cyan + x_grad * magenta

    # Apply neon rim strongest on highlights & edges, keeping center skin natural and legible
    mask = _radial_mask(h, w, rx=0.34, ry=0.42)
    edge_weight = np.clip(0.22 + 0.48 * mask + 0.25 * (lum ** 1.5), 0.0, 0.65)
    lit = base * (1.0 - edge_weight * 0.55) + rim_color * (edge_weight * 0.55)

    # Subtle screen blend on bright speculars
    final = np.clip(1.0 - (1.0 - lit) * (1.0 - 0.12 * rim_color * lum), 0.0, 1.0)
    out = Image.fromarray((final * 255).round().astype(np.uint8))
    out = ImageEnhance.Contrast(out).enhance(1.08)
    out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=85, threshold=3))
    return out


def _anime_cel_portrait(img: Image.Image) -> Image.Image:
    """Modern cel-shaded digital illustration with smooth painterly skin and clean contours."""
    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    # Two-stage edge-preserving smoothing produces clean anime/editorial paint planes
    smooth = cv2.edgePreservingFilter(bgr, flags=1, sigma_s=50, sigma_r=0.35)
    smooth = cv2.bilateralFilter(smooth, d=9, sigmaColor=55, sigmaSpace=55)

    # Delicate dark-espresso contours ONLY on strong edges (never harsh black scribbles)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 130)
    edges = cv2.GaussianBlur(edges.astype(np.float32) / 255.0, (3, 3), 0)[..., None]
    ink_tint = np.array([34, 24, 30], dtype=np.float32)  # BGR dark plum/espresso
    cel = smooth.astype(np.float32) * (1.0 - 0.42 * edges) + ink_tint * (0.42 * edges)

    out = Image.fromarray(cv2.cvtColor(np.clip(cel, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
    out = ImageEnhance.Color(out).enhance(1.22)
    out = ImageEnhance.Contrast(out).enhance(1.08)
    return out


def _pixelpersona_retro(img: Image.Image, grid_size: int = 56) -> Image.Image:
    """Crisp, vibrant modern indie-game pixel portrait matching the PixelPersona brand."""
    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    clean = cv2.bilateralFilter(bgr, d=9, sigmaColor=55, sigmaSpace=55)
    clean_pil = Image.fromarray(cv2.cvtColor(clean, cv2.COLOR_BGR2RGB))
    clean_pil = ImageEnhance.Color(clean_pil).enhance(1.25)
    clean_pil = ImageEnhance.Contrast(clean_pil).enhance(1.14)

    tiny = clean_pil.resize((grid_size, grid_size), Image.Resampling.BILINEAR)
    quant = tiny.quantize(
        colors=24, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    ).convert("RGB")
    return quant.resize(img.size, Image.Resampling.NEAREST)


def _editorial_noir(img: Image.Image) -> Image.Image:
    """Classic Leica Monochrom fine-art monochrome portrait with subtle studio vignette."""
    gray = ImageOps.grayscale(img)
    gray = ImageOps.autocontrast(gray, cutoff=1)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    # Smooth S-curve for rich editorial blacks and luminous skin midtones
    s_curve = np.clip(0.5 + 0.5 * np.tanh((arr - 0.48) * 2.4) / np.tanh(1.2), 0.0, 1.0)
    h, w = s_curve.shape
    mask = _radial_mask(h, w, rx=0.45, ry=0.50)[..., 0]
    vignetted = np.clip(s_curve * (1.0 - 0.25 * mask), 0.0, 1.0)
    out = Image.fromarray((vignetted * 255).round().astype(np.uint8), mode="L").convert("RGB")
    out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=85, threshold=3))
    return out


def generate_auto_personas(
    image: Image.Image,
    target_size: int = 512,
) -> AutoPersonaPack:
    """Automatically align an uploaded photo and create 6 crisp studio personas."""
    aligned, detected = auto_align_face(image, target_size=target_size)
    studio = _studio_magazine_hd(aligned)
    styles = {
        "Studio Magazine HD": studio,
        "Golden Hour Cinema": _golden_hour_cinema(studio),
        "Cyberpunk Split-Light": _cyberpunk_split_light(studio),
        "Anime Cel Portrait": _anime_cel_portrait(studio),
        "PixelPersona Retro": _pixelpersona_retro(studio, grid_size=56),
        "Editorial Noir": _editorial_noir(studio),
    }
    return AutoPersonaPack(
        aligned_original=aligned,
        face_detected=detected,
        styles=styles,
    )


def build_smooth_blend_morph(
    img_a: Image.Image,
    img_b: Image.Image,
    steps: int = 12,
    size: int = 384,
) -> list[Image.Image]:
    """Create a smooth cosine-eased morph sequence between two aligned portraits."""
    a = img_a.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    b = img_b.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    arr_a = np.asarray(a, dtype=np.float32)
    arr_b = np.asarray(b, dtype=np.float32)
    frames: list[Image.Image] = []
    for i in range(steps):
        t = i / max(1, steps - 1)
        alpha = 0.5 - 0.5 * np.cos(np.pi * t)
        frame = np.clip((1.0 - alpha) * arr_a + alpha * arr_b, 0, 255).astype(np.uint8)
        frames.append(Image.fromarray(frame))
    return frames


def restore_gan_face(img: Image.Image, suppress_chroma_artifacts: bool = True) -> Image.Image:
    """Clean chroma noise/checkerboard speckles and sharpen GAN outputs."""
    rgb = np.asarray(img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if suppress_chroma_artifacts:
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        cr = cv2.medianBlur(cr, 5)
        cb = cv2.medianBlur(cb, 5)
        bgr = cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)
        bgr = cv2.bilateralFilter(bgr, d=5, sigmaColor=28, sigmaSpace=28)

    out = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    out = ImageEnhance.Contrast(out).enhance(1.06)
    out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=3))
    return out
