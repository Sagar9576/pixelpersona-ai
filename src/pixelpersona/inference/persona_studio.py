"""Automatic zero-friction Photo-to-Persona alignment, enhancement, stylization,
and GAN artifact suppression for PixelPersona AI Studio.

Every transformation runs with optimal studio defaults so end users can upload
any photo and immediately receive crisp 512x512 studio personas without manual tuning.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


@dataclass
class AutoPersonaPack:
    """Bundle of crisp 512x512 personas automatically generated from an uploaded photo."""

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
        # Downscale very large photos for fast, reliable face detection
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
            # Select the largest detected face
            fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            fx, fy, fw, fh = (
                int(fx / scale),
                int(fy / scale),
                int(fw / scale),
                int(fh / scale),
            )
            # Frame a natural portrait crop (headroom + shoulders)
            cx = fx + fw * 0.5
            cy = fy + fh * 0.45
            side = int(max(fw, fh) * 2.15)
            side = min(side, min(w, h))
            x1 = int(np.clip(cx - side / 2, 0, w - side))
            y1 = int(np.clip(cy - side / 2, 0, h - side))
            crop_box = (x1, y1, x1 + side, y1 + side)
            face_detected = True

    if crop_box is None:
        # Clean square center crop slightly biased upward for portraits
        side = min(w, h)
        x1 = (w - side) // 2
        y1 = max(0, int((h - side) * 0.35))
        crop_box = (x1, y1, x1 + side, y1 + side)

    cropped = img.crop(crop_box)
    aligned = cropped.resize((target_size, target_size), Image.Resampling.LANCZOS)
    return aligned, face_detected


def _studio_portrait_enhance(img: Image.Image) -> Image.Image:
    """Automatic studio lighting, clean skin tone balance, and subtle portrait bokeh."""
    rgb = np.asarray(img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Balanced luminance via gentle LAB CLAHE
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    l_blend = cv2.addWeighted(l_ch, 0.65, l_eq, 0.35, 0)
    balanced = cv2.cvtColor(cv2.merge([l_blend, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # Gentle edge-preserving skin polish (fast and natural)
    polished = cv2.bilateralFilter(balanced, d=5, sigmaColor=24, sigmaSpace=24)
    crisp = cv2.addWeighted(balanced, 0.65, polished, 0.35, 0)

    # Subtle portrait bokeh around background edges
    h, w = crisp.shape[:2]
    blurred = cv2.GaussianBlur(crisp, (0, 0), sigmaX=7.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = ((xx - w * 0.5) / (w * 0.38)) ** 2 + ((yy - h * 0.47) / (h * 0.44)) ** 2
    mask = np.clip((dist - 0.65) / 0.85, 0.0, 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=15.0)[..., None]
    bokeh = (crisp * (1.0 - 0.55 * mask) + blurred * (0.55 * mask)).astype(np.uint8)

    out = Image.fromarray(cv2.cvtColor(bokeh, cv2.COLOR_BGR2RGB))
    out = ImageEnhance.Color(out).enhance(1.06)
    out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=75, threshold=3))
    return out


def _pixel_art_persona(img: Image.Image, grid_size: int = 64) -> Image.Image:
    """Crisp retro PixelPersona avatar with edge-clean quantization."""
    rgb = np.asarray(img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # Smooth noise while keeping eyes/hair edges sharp before pixelation
    smooth = cv2.bilateralFilter(bgr, d=9, sigmaColor=55, sigmaSpace=55)
    smooth_pil = Image.fromarray(cv2.cvtColor(smooth, cv2.COLOR_BGR2RGB))
    smooth_pil = ImageEnhance.Color(smooth_pil).enhance(1.22)
    smooth_pil = ImageEnhance.Contrast(smooth_pil).enhance(1.12)

    tiny = smooth_pil.resize((grid_size, grid_size), Image.Resampling.BILINEAR)
    quant = tiny.quantize(colors=28, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")
    return quant.resize(img.size, Image.Resampling.NEAREST)


def _cyber_neon_persona(img: Image.Image) -> Image.Image:
    """Modern editorial cyber-neon studio persona with crisp indigo/cyan/magenta lighting."""
    rgb = np.asarray(img).astype(np.float32) / 255.0
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # Three-stop gradient map: deep indigo shadows -> violet mids -> crisp cyan highlights
    c_shadow = np.array([15, 18, 52], dtype=np.float32) / 255.0
    c_mid = np.array([124, 58, 237], dtype=np.float32) / 255.0
    c_hi = np.array([103, 232, 249], dtype=np.float32) / 255.0

    t = np.clip(gray, 0.0, 1.0)[..., None]
    low = c_shadow * (1.0 - np.clip(t * 2.0, 0, 1)) + c_mid * np.clip(t * 2.0, 0, 1)
    high = c_mid * (1.0 - np.clip((t - 0.5) * 2.0, 0, 1)) + c_hi * np.clip((t - 0.5) * 2.0, 0, 1)
    duotone = np.where(t < 0.5, low, high)

    # Blend original natural highlights back so identity remains unmistakable
    blended = np.clip(duotone * 0.62 + rgb * 0.38, 0.0, 1.0)
    out = Image.fromarray((blended * 255).round().astype(np.uint8))
    out = ImageEnhance.Contrast(out).enhance(1.18)
    out = out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=2))
    return out


def _editorial_noir_persona(img: Image.Image) -> Image.Image:
    """High-contrast silver-gelatin monochrome studio portrait."""
    gray = ImageOps.grayscale(img)
    gray = ImageOps.autocontrast(gray, cutoff=1)
    gray = ImageEnhance.Contrast(gray).enhance(1.22)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=1.2, percent=115, threshold=2))
    return gray.convert("RGB")


def _digital_painting_persona(img: Image.Image) -> Image.Image:
    """Painterly oil/digital illustration persona with clean brush-smoothed surfaces."""
    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    smooth = cv2.edgePreservingFilter(bgr, flags=1, sigma_s=45, sigma_r=0.35)
    painterly = cv2.bilateralFilter(smooth, d=9, sigmaColor=60, sigmaSpace=60)
    out = Image.fromarray(cv2.cvtColor(painterly, cv2.COLOR_BGR2RGB))
    out = ImageEnhance.Color(out).enhance(1.22)
    out = ImageEnhance.Contrast(out).enhance(1.10)
    out = out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=85, threshold=3))
    return out


def generate_auto_personas(
    image: Image.Image,
    target_size: int = 512,
) -> AutoPersonaPack:
    """Automatically align an uploaded photo and create 5 crisp studio personas."""
    aligned, detected = auto_align_face(image, target_size=target_size)
    enhanced = _studio_portrait_enhance(aligned)
    styles = {
        "Studio HD Portrait": enhanced,
        "PixelPersona Art": _pixel_art_persona(enhanced, grid_size=64),
        "Cyber Neon": _cyber_neon_persona(enhanced),
        "Digital Illustration": _digital_painting_persona(enhanced),
        "Editorial Noir": _editorial_noir_persona(enhanced),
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
        # Smoothstep easing feels much more natural than linear crossfade
        alpha = 0.5 - 0.5 * np.cos(np.pi * t)
        frame = np.clip((1.0 - alpha) * arr_a + alpha * arr_b, 0, 255).astype(np.uint8)
        frames.append(Image.fromarray(frame))
    return frames


def restore_gan_face(img: Image.Image, suppress_chroma_artifacts: bool = True) -> Image.Image:
    """Clean chroma noise/checkerboard speckles and sharpen GAN outputs."""
    rgb = np.asarray(img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if suppress_chroma_artifacts:
        # Median filter only on Cr/Cb chroma channels eliminates purple/magenta speckles
        # without blurring facial luminance edges!
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        cr = cv2.medianBlur(cr, 5)
        cb = cv2.medianBlur(cb, 5)
        bgr = cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)
        bgr = cv2.bilateralFilter(bgr, d=5, sigmaColor=28, sigmaSpace=28)

    out = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    out = ImageEnhance.Contrast(out).enhance(1.06)
    out = out.filter(ImageFilter.UnsharpMask(radius=1.1, percent=105, threshold=2))
    return out
