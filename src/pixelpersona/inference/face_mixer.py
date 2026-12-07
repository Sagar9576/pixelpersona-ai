"""Canonical eye-aligned 478-landmark face mixing & geometric morphing engine.

Pipeline for real-world photos and AI studio portraits:
1. Canonical similarity alignment using MediaPipe 478-point eye/mouth landmarks
   (levels head tilt and normalizes scale so selfies align cleanly with any target).
2. LAB facial skin-tone & lighting harmonization inside the facial oval.
3. SciPy Delaunay triangle affine warping (pixel-exact eye/nose/lip alignment).
4. OpenCV Poisson seamless cloning (cv2.NORMAL_CLONE) blended with feathered
   harmonization for invisible boundaries and zero hair/background ghosting.
"""

from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy.spatial import Delaunay

from pixelpersona.inference.persona_studio import auto_align_face

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

# Clean anatomical landmarks across oval, brows, eyes + irises, nose, lips, cheeks.
KEY_LANDMARK_INDICES: tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    70, 63, 105, 66, 107,
    336, 296, 334, 293, 300,
    33, 160, 158, 133, 153, 144, 468,
    362, 385, 387, 263, 373, 380, 473,
    168, 6, 197, 195, 5, 4, 1, 98, 327,
    61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 13, 14,
    50, 280, 205, 425,
)

FACE_OVAL_INDICES: tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)

# Inner facial features (eyebrows, eyes, nose, lips, cheeks, chin) for tighter seamless clone mask
INNER_FACE_INDICES: tuple[int, ...] = (
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
)

_LANDMARKER = None


@dataclass
class FaceMixResult:
    """Result of mixing two faces into a brand-new composite portrait."""

    image: Image.Image
    aligned_a: Image.Image
    aligned_b: Image.Image
    landmarks_matched: bool
    alpha: float


def _get_landmarker():
    """Lazily initialize MediaPipe FaceLandmarker (downloads 3.7 MB task once)."""
    global _LANDMARKER
    if _LANDMARKER is not None:
        return _LANDMARKER

    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except Exception:
        return None

    cache_dir = Path.home() / ".cache" / "pixelpersona"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / "face_landmarker.task"
    if not model_path.is_file():
        urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(model_path))

    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        num_faces=1,
        min_face_detection_confidence=0.30,
        min_face_presence_confidence=0.30,
    )
    _LANDMARKER = (mp, mp_vision.FaceLandmarker.create_from_options(options))
    return _LANDMARKER


def _detect_raw_landmarks(rgb: np.ndarray) -> np.ndarray | None:
    """Return full (N, 2) pixel coordinates for all detected MediaPipe landmarks."""
    bundle = _get_landmarker()
    if bundle is None:
        return None
    mp, detector = bundle
    h, w = rgb.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = detector.detect(mp_img)
    if not result.face_landmarks:
        return None
    lms = result.face_landmarks[0]
    return np.array([[lm.x * (w - 1), lm.y * (h - 1)] for lm in lms], dtype=np.float32)


def align_face_canonical(
    image: Image.Image,
    target_size: int = 512,
) -> tuple[Image.Image, bool]:
    """Level head roll and normalize face scale using exact MediaPipe eye coordinates.

    Places left/right eye centers cleanly at canonical portrait positions
    ``(0.35*S, 0.43*S)`` and ``(0.65*S, 0.43*S)`` so tilted or zoomed selfies
    warp cleanly onto studio portraits with minimal distortion.
    """
    img = ImageOps.exif_transpose(image).convert("RGB")
    w, h = img.size
    rgb = np.asarray(img, dtype=np.uint8)

    # Detect on a reasonably sized copy for speed and accuracy
    det_scale = min(1.0, 1024.0 / max(w, h))
    det_rgb = (
        cv2.resize(rgb, (max(1, int(w * det_scale)), max(1, int(h * det_scale))))
        if det_scale < 1.0
        else rgb
    )
    raw_lms = _detect_raw_landmarks(det_rgb)
    if raw_lms is None:
        return auto_align_face(img, target_size=target_size)

    pts = raw_lms / det_scale
    # Eye centers via inner+outer eye corners (rock-solid even with glasses/blinks)
    left_eye = 0.5 * (pts[33] + pts[133])
    right_eye = 0.5 * (pts[362] + pts[263])

    dx = float(right_eye[0] - left_eye[0])
    dy = float(right_eye[1] - left_eye[1])
    iod = math.hypot(dx, dy)
    if iod < 8.0:
        return auto_align_face(img, target_size=target_size)

    angle_deg = math.degrees(math.atan2(dy, dx))
    desired_iod = 0.29 * target_size
    scale = desired_iod / iod
    eye_center = (float(0.5 * (left_eye[0] + right_eye[0])), float(0.5 * (left_eye[1] + right_eye[1])))

    mat = cv2.getRotationMatrix2D(eye_center, angle_deg, scale)
    mat[0, 2] += (0.50 * target_size) - eye_center[0]
    mat[1, 2] += (0.43 * target_size) - eye_center[1]

    aligned_rgb = cv2.warpAffine(
        rgb,
        mat,
        (target_size, target_size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return Image.fromarray(aligned_rgb), True


def _boundary_points(w: int, h: int) -> np.ndarray:
    xs = [0, w // 4, w // 2, (3 * w) // 4, w - 1]
    ys = [0, h // 4, h // 2, (3 * h) // 4, h - 1]
    pts: list[tuple[float, float]] = []
    for x in xs:
        pts.append((float(x), 0.0))
        pts.append((float(x), float(h - 1)))
    for y in ys[1:-1]:
        pts.append((0.0, float(y)))
        pts.append((float(w - 1), float(y)))
    return np.array(pts, dtype=np.float32)


def detect_face_landmarks(img: Image.Image) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Detect curated facial keypoints + border anchors and facial oval polygon."""
    rgb = np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
    h, w = rgb.shape[:2]
    raw = _detect_raw_landmarks(rgb)
    if raw is None:
        return None, None

    max_idx = len(raw) - 1
    face_pts = np.array(
        [
            [
                float(np.clip(raw[min(i, max_idx), 0], 1.0, w - 2.0)),
                float(np.clip(raw[min(i, max_idx), 1], 1.0, h - 2.0)),
            ]
            for i in KEY_LANDMARK_INDICES
        ],
        dtype=np.float32,
    )
    oval_pts = np.array(
        [
            [
                float(np.clip(raw[min(i, max_idx), 0], 0.0, w - 1.0)),
                float(np.clip(raw[min(i, max_idx), 1], 0.0, h - 1.0)),
            ]
            for i in FACE_OVAL_INDICES
        ],
        dtype=np.int32,
    )
    all_pts = np.vstack([face_pts, _boundary_points(w, h)])
    return all_pts, oval_pts


def _harmonize_lighting_lab(
    img_a: np.ndarray,
    img_b: np.ndarray,
    oval_a: np.ndarray,
    oval_b: np.ndarray,
    alpha: float,
    strength: float = 0.72,
) -> tuple[np.ndarray, np.ndarray]:
    """Harmonize skin luminance & warmth between two faces in LAB space."""
    h, w = img_a.shape[:2]
    mask_a = np.zeros((h, w), dtype=np.uint8)
    mask_b = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask_a, cv2.convexHull(oval_a), 255)
    cv2.fillConvexPoly(mask_b, cv2.convexHull(oval_b), 255)

    lab_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_b = cv2.cvtColor(img_b, cv2.COLOR_RGB2LAB).astype(np.float32)

    if mask_a.sum() < 50 or mask_b.sum() < 50:
        return img_a, img_b

    mean_a, std_a = cv2.meanStdDev(lab_a, mask=mask_a)
    mean_b, std_b = cv2.meanStdDev(lab_b, mask=mask_b)
    mean_a, std_a = mean_a.flatten(), np.maximum(std_a.flatten(), 5.0)
    mean_b, std_b = mean_b.flatten(), np.maximum(std_b.flatten(), 5.0)

    target_mean = (1.0 - alpha) * mean_a + alpha * mean_b
    target_std = (1.0 - alpha) * std_a + alpha * std_b

    def _adjust(lab: np.ndarray, m: np.ndarray, s: np.ndarray) -> np.ndarray:
        shifted = (lab - m) * np.clip(target_std / s, 0.70, 1.40) + target_mean
        blended = lab * (1.0 - strength) + shifted * strength
        return cv2.cvtColor(np.clip(blended, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

    return _adjust(lab_a, mean_a, std_a), _adjust(lab_b, mean_b, std_b)


def _warp_triangle_blend(
    img_a: np.ndarray,
    img_b: np.ndarray,
    out_canvas: np.ndarray,
    t_a: np.ndarray,
    t_b: np.ndarray,
    t_m: np.ndarray,
    alpha: float,
) -> None:
    """Affine-warp matching triangles from A and B into target triangle M and blend."""
    r_m = cv2.boundingRect(t_m)
    x_m, y_m, w_m, h_m = r_m
    if w_m <= 0 or h_m <= 0:
        return

    r_a = cv2.boundingRect(t_a)
    r_b = cv2.boundingRect(t_b)
    if r_a[2] <= 0 or r_a[3] <= 0 or r_b[2] <= 0 or r_b[3] <= 0:
        return

    h_img, w_img = img_a.shape[:2]
    x_a, y_a, w_a, h_a = (
        max(0, r_a[0]),
        max(0, r_a[1]),
        min(r_a[2], w_img - max(0, r_a[0])),
        min(r_a[3], h_img - max(0, r_a[1])),
    )
    x_b, y_b, w_b, h_b = (
        max(0, r_b[0]),
        max(0, r_b[1]),
        min(r_b[2], w_img - max(0, r_b[0])),
        min(r_b[3], h_img - max(0, r_b[1])),
    )
    if w_a <= 0 or h_a <= 0 or w_b <= 0 or h_b <= 0:
        return

    t_a_rel = np.float32([[p[0] - x_a, p[1] - y_a] for p in t_a])
    t_b_rel = np.float32([[p[0] - x_b, p[1] - y_b] for p in t_b])
    t_m_rel = np.float32([[p[0] - x_m, p[1] - y_m] for p in t_m])

    patch_a = img_a[y_a : y_a + h_a, x_a : x_a + w_a]
    patch_b = img_b[y_b : y_b + h_b, x_b : x_b + w_b]

    mat_a = cv2.getAffineTransform(t_a_rel, t_m_rel)
    mat_b = cv2.getAffineTransform(t_b_rel, t_m_rel)

    warp_a = cv2.warpAffine(
        patch_a, mat_a, (w_m, h_m), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    warp_b = cv2.warpAffine(
        patch_b, mat_b, (w_m, h_m), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )

    blended = (1.0 - alpha) * warp_a.astype(np.float32) + alpha * warp_b.astype(np.float32)

    mask = np.zeros((h_m, w_m, 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(np.round(t_m_rel)), (1.0, 1.0, 1.0), lineType=cv2.LINE_AA)

    y_end = min(y_m + h_m, h_img)
    x_end = min(x_m + w_m, w_img)
    ch, cw = y_end - y_m, x_end - x_m
    if ch <= 0 or cw <= 0:
        return

    roi = out_canvas[y_m:y_end, x_m:x_end]
    m_crop = mask[:ch, :cw]
    out_canvas[y_m:y_end, x_m:x_end] = roi * (1.0 - m_crop) + blended[:ch, :cw] * m_crop


def _poisson_and_feathered_fuse(
    warped_rgb: np.ndarray,
    base_rgb: np.ndarray,
    oval_pts: np.ndarray,
) -> np.ndarray:
    """Fuse warped face into target portrait using Poisson seamlessClone + soft feathering."""
    h, w = base_rgb.shape[:2]
    hull = cv2.convexHull(oval_pts.astype(np.int32))
    raw_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(raw_mask, hull, 255)

    # Erode cleanly inside hairline/jawline so dark hair never creates Poisson bleed halos
    k = max(5, int(min(h, w) * 0.032) | 1)
    inner_mask = cv2.erode(raw_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    # Keep 2px safety margin from image edges required by cv2.seamlessClone
    inner_mask[:2, :] = 0
    inner_mask[-2:, :] = 0
    inner_mask[:, :2] = 0
    inner_mask[:, -2:] = 0

    blur = max(9, int(min(h, w) * 0.055) | 1)
    soft_mask = cv2.GaussianBlur(inner_mask.astype(np.float32) / 255.0, (blur, blur), 0)[..., None]
    feathered = warped_rgb.astype(np.float32) * soft_mask + base_rgb.astype(np.float32) * (1.0 - soft_mask)

    ys, xs = np.where(inner_mask > 0)
    if len(xs) < 100:
        return np.clip(feathered, 0, 255).round().astype(np.uint8)

    cx = int(np.clip((xs.min() + xs.max()) // 2, 2, w - 3))
    cy = int(np.clip((ys.min() + ys.max()) // 2, 2, h - 3))
    try:
        poisson_bgr = cv2.seamlessClone(
            cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2BGR),
            cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR),
            inner_mask,
            (cx, cy),
            cv2.NORMAL_CLONE,
        )
        poisson_rgb = cv2.cvtColor(poisson_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        # 68% Poisson (invisible boundary lighting) + 32% feathered LAB blend (rich skin tone)
        fused = 0.68 * poisson_rgb + 0.32 * feathered
        return np.clip(fused, 0, 255).round().astype(np.uint8)
    except cv2.error:
        return np.clip(feathered, 0, 255).round().astype(np.uint8)


def warp_and_mix_arrays(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    oval_a: np.ndarray,
    oval_b: np.ndarray,
    alpha: float = 0.48,
    tri_simplices: np.ndarray | None = None,
) -> Image.Image:
    """Perform lighting-harmonized Delaunay triangle face mixing at blend ratio ``alpha``."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    if alpha <= 1e-4:
        return Image.fromarray(arr_a)
    if alpha >= 1.0 - 1e-4:
        return Image.fromarray(arr_b)

    adj_a, adj_b = _harmonize_lighting_lab(arr_a, arr_b, oval_a, oval_b, alpha)
    pts_m = (1.0 - alpha) * pts_a + alpha * pts_b

    simplices = tri_simplices if tri_simplices is not None else Delaunay(pts_m).simplices
    canvas = (1.0 - alpha) * adj_a.astype(np.float32) + alpha * adj_b.astype(np.float32)

    for tri in simplices:
        i, j, k = int(tri[0]), int(tri[1]), int(tri[2])
        _warp_triangle_blend(
            adj_a,
            adj_b,
            canvas,
            np.float32([pts_a[i], pts_a[j], pts_a[k]]),
            np.float32([pts_b[i], pts_b[j], pts_b[k]]),
            np.float32([pts_m[i], pts_m[j], pts_m[k]]),
            alpha=alpha,
        )

    mixed = Image.fromarray(np.clip(canvas, 0, 255).round().astype(np.uint8))
    mixed = ImageEnhance.Contrast(mixed).enhance(1.04)
    mixed = mixed.filter(ImageFilter.UnsharpMask(radius=1.0, percent=65, threshold=3))
    return mixed


def mix_two_faces(
    image_a: Image.Image,
    image_b: Image.Image,
    alpha: float = 0.50,
    target_size: int = 512,
    already_aligned: bool = False,
) -> FaceMixResult:
    """Canonically eye-align two photos and create 1 crisp, realistic mixed person."""
    if already_aligned:
        aligned_a = image_a.convert("RGB").resize((target_size, target_size), Image.Resampling.LANCZOS)
        aligned_b = image_b.convert("RGB").resize((target_size, target_size), Image.Resampling.LANCZOS)
    else:
        aligned_a, _ = align_face_canonical(image_a, target_size=target_size)
        aligned_b, _ = align_face_canonical(image_b, target_size=target_size)

    pts_a, oval_a = detect_face_landmarks(aligned_a)
    pts_b, oval_b = detect_face_landmarks(aligned_b)

    arr_a = np.asarray(aligned_a, dtype=np.uint8)
    arr_b = np.asarray(aligned_b, dtype=np.uint8)

    if pts_a is not None and pts_b is not None and oval_a is not None and oval_b is not None:
        mixed = warp_and_mix_arrays(arr_a, arr_b, pts_a, pts_b, oval_a, oval_b, alpha=alpha)
        return FaceMixResult(
            image=mixed,
            aligned_a=aligned_a,
            aligned_b=aligned_b,
            landmarks_matched=True,
            alpha=alpha,
        )

    blended = np.clip(
        (1.0 - alpha) * arr_a.astype(np.float32) + alpha * arr_b.astype(np.float32), 0, 255
    ).astype(np.uint8)
    return FaceMixResult(
        image=Image.fromarray(blended),
        aligned_a=aligned_a,
        aligned_b=aligned_b,
        landmarks_matched=False,
        alpha=alpha,
    )


def create_ai_hybrid_persona(
    user_image: Image.Image,
    ai_partner_image: Image.Image,
    mix_strength: float = 0.44,
    target_size: int = 512,
    user_already_aligned: bool = False,
) -> FaceMixResult:
    """Seamlessly fuse the user's face with an AI studio portrait using canonical eye
    alignment, Delaunay triangle warping, LAB harmonization, and Poisson seamlessClone.
    """
    if user_already_aligned:
        aligned_a = user_image.convert("RGB").resize((target_size, target_size), Image.Resampling.LANCZOS)
    else:
        aligned_a, _ = align_face_canonical(user_image, target_size=target_size)
    aligned_b = ai_partner_image.convert("RGB").resize((target_size, target_size), Image.Resampling.LANCZOS)

    pts_a, oval_a = detect_face_landmarks(aligned_a)
    pts_b, oval_b = detect_face_landmarks(aligned_b)

    arr_a = np.asarray(aligned_a, dtype=np.uint8)
    arr_b = np.asarray(aligned_b, dtype=np.uint8)

    if pts_a is None or pts_b is None or oval_a is None or oval_b is None:
        return mix_two_faces(
            aligned_a, aligned_b, alpha=mix_strength, target_size=target_size, already_aligned=True
        )

    # 1. Harmonize user skin tone cleanly toward the AI studio lighting
    adj_a, adj_b = _harmonize_lighting_lab(arr_a, arr_b, oval_a, oval_b, alpha=0.72, strength=0.78)

    # 2. Warp user's face features directly onto AI portrait's exact landmark coordinates
    simplices = Delaunay(pts_b).simplices
    warped_mix = adj_b.astype(np.float32).copy()
    for tri in simplices:
        i, j, k = int(tri[0]), int(tri[1]), int(tri[2])
        _warp_triangle_blend(
            adj_a,
            adj_b,
            warped_mix,
            np.float32([pts_a[i], pts_a[j], pts_a[k]]),
            np.float32([pts_b[i], pts_b[j], pts_b[k]]),
            np.float32([pts_b[i], pts_b[j], pts_b[k]]),
            alpha=mix_strength,
        )

    warped_u8 = np.clip(warped_mix, 0, 255).round().astype(np.uint8)

    # 3. Seamless Poisson + feathered fusion into the crisp AI hairstyle & background
    fused = _poisson_and_feathered_fuse(warped_u8, arr_b, oval_b)
    hybrid = Image.fromarray(fused)
    hybrid = ImageEnhance.Contrast(hybrid).enhance(1.03)
    hybrid = hybrid.filter(ImageFilter.UnsharpMask(radius=1.0, percent=65, threshold=3))

    return FaceMixResult(
        image=hybrid,
        aligned_a=aligned_a,
        aligned_b=aligned_b,
        landmarks_matched=True,
        alpha=mix_strength,
    )


def geometric_morph_sequence(
    image_a: Image.Image,
    image_b: Image.Image,
    steps: int = 10,
    size: int = 384,
    already_aligned: bool = False,
) -> tuple[list[Image.Image], bool]:
    """Generate a smooth true geometric Delaunay morph from Face A into Face B."""
    if already_aligned:
        aligned_a = image_a.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
        aligned_b = image_b.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    else:
        aligned_a, _ = align_face_canonical(image_a, target_size=size)
        aligned_b, _ = align_face_canonical(image_b, target_size=size)

    pts_a, oval_a = detect_face_landmarks(aligned_a)
    pts_b, oval_b = detect_face_landmarks(aligned_b)
    arr_a = np.asarray(aligned_a, dtype=np.uint8)
    arr_b = np.asarray(aligned_b, dtype=np.uint8)

    frames: list[Image.Image] = []
    alphas = np.linspace(0.0, 1.0, max(2, steps))

    if pts_a is not None and pts_b is not None and oval_a is not None and oval_b is not None:
        mid_pts = 0.5 * pts_a + 0.5 * pts_b
        simplices = Delaunay(mid_pts).simplices
        for a in alphas:
            frames.append(
                warp_and_mix_arrays(
                    arr_a,
                    arr_b,
                    pts_a,
                    pts_b,
                    oval_a,
                    oval_b,
                    alpha=float(a),
                    tri_simplices=simplices,
                )
            )
        return frames, True

    for a in alphas:
        blended = np.clip(
            (1.0 - a) * arr_a.astype(np.float32) + a * arr_b.astype(np.float32), 0, 255
        ).astype(np.uint8)
        frames.append(Image.fromarray(blended))
    return frames, False
