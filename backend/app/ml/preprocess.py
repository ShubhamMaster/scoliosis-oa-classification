"""Radiograph preprocessing pipeline.

X-rays arriving from different clinics vary wildly in exposure, contrast,
border framing and bit depth. This module normalises them into a single
canonical tensor so the CNN sees a consistent input distribution.

Stages
------
1. Decode (any 8/16-bit grayscale or colour source) -> single-channel float.
2. Auto-crop uninformative black/white borders left by scanner plates.
3. CLAHE — local contrast enhancement that lifts trabecular detail without
   blowing out the cortical bone.
4. Edge-preserving denoise — suppresses sensor grain, keeps joint margins.
5. Letterbox resize to a square canvas (no anatomy-distorting stretch).
6. Per-image intensity normalisation, then ImageNet statistics so the
   pretrained backbone sees what it was trained on.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# ImageNet statistics — the backbones are pretrained with these.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_CLAHE = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))


@dataclass
class PreprocessResult:
    """Everything downstream stages need from one preprocessing pass."""

    tensor_input: np.ndarray  # (3, H, W) float32, normalised — model input
    display_gray: np.ndarray  # (H, W) uint8 — enhanced image shown in the UI
    original_size: tuple[int, int]  # (width, height) of the decoded source
    working_size: int
    crop_box: tuple[int, int, int, int]  # x, y, w, h applied during border crop
    stages: list[str]
    # x, y, width, height of the radiograph inside the square canvas, normalised to 0-1.
    content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


class ImageDecodeError(ValueError):
    """Raised when the uploaded bytes are not a readable image."""


def decode_image(raw: bytes) -> np.ndarray:
    """Decode arbitrary image bytes into a 2-D uint8 grayscale array."""
    buffer = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ImageDecodeError("The uploaded file could not be decoded as an image.")

    # Drop alpha, collapse colour to luminance.
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 16-bit radiographs are common — rescale to 8-bit using the actual range.
    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        lo, hi = float(image.min()), float(image.max())
        image = np.zeros_like(image) if hi <= lo else (image - lo) / (hi - lo) * 255.0
        image = image.astype(np.uint8)

    return np.ascontiguousarray(image)


def _crop_uniform_border(gray: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Trim flat black/white margins so the anatomy fills the frame.

    Falls back to the full frame whenever the detected content area looks
    implausible (<40% of either dimension), which protects genuinely dark
    but valid radiographs from being over-cropped.
    """
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Otsu separates the exposed field from the collimator border.
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray, (0, 0, width, height)

    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w < width * 0.4 or h < height * 0.4:
        return gray, (0, 0, width, height)

    # Keep a small margin so we never clip anatomy touching the content edge.
    pad_x, pad_y = int(w * 0.02), int(h * 0.02)
    x = max(0, x - pad_x)
    y = max(0, y - pad_y)
    w = min(width - x, w + 2 * pad_x)
    h = min(height - y, h + 2 * pad_y)
    return gray[y : y + h, x : x + w], (x, y, w, h)


def _letterbox(gray: np.ndarray, size: int) -> np.ndarray:
    """Resize onto a square canvas without changing the aspect ratio.

    Distorting a radiograph changes joint-space width and curve geometry, so
    padding is the only safe way to reach a fixed input shape.
    """
    height, width = gray.shape
    scale = size / max(height, width)
    new_w, new_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((size, size), dtype=resized.dtype)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def _letterbox_box(height: int, width: int, size: int) -> tuple[float, float, float, float]:
    """Normalised (x, y, w, h) that `_letterbox` gives an image of this shape."""
    scale = size / max(height, width)
    new_w, new_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    top, left = (size - new_h) // 2, (size - new_w) // 2
    return (left / size, top / size, new_w / size, new_h / size)


def preprocess(raw: bytes, size: int = 320, *, enhance: bool = True) -> PreprocessResult:
    """Run the full pipeline and return both model input and display image."""
    return preprocess_gray(decode_image(raw), size, enhance=enhance)


def preprocess_gray(gray: np.ndarray, size: int = 320, *, enhance: bool = True) -> PreprocessResult:
    """The same pipeline for an image that is already decoded (used when scoring crops)."""
    original_size = (int(gray.shape[1]), int(gray.shape[0]))
    stages: list[str] = ["decode"]

    cropped, crop_box = _crop_uniform_border(gray)
    stages.append("border-crop")

    if enhance:
        cropped = _CLAHE.apply(cropped)
        stages.append("clahe")
        # Bilateral filtering removes grain while preserving the sharp cortical
        # edges that both the KL grade and the Cobb angle depend on.
        cropped = cv2.bilateralFilter(cropped, d=5, sigmaColor=45, sigmaSpace=45)
        stages.append("edge-preserving-denoise")

    canvas = _letterbox(cropped, size)
    content_box = _letterbox_box(cropped.shape[0], cropped.shape[1], size)
    stages.append(f"letterbox-{size}")

    display_gray = canvas.copy()

    # Per-image standardisation first (handles exposure drift between machines),
    # then ImageNet stats so the pretrained weights stay in-distribution.
    arr = canvas.astype(np.float32) / 255.0
    mean, std = float(arr.mean()), float(arr.std())
    if std > 1e-5:
        arr = np.clip((arr - mean) / (std * 4.0) + 0.5, 0.0, 1.0)
    stages.append("intensity-normalise")

    rgb = np.repeat(arr[:, :, None], 3, axis=2)
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor_input = np.ascontiguousarray(rgb.transpose(2, 0, 1).astype(np.float32))
    stages.append("imagenet-normalise")

    return PreprocessResult(
        tensor_input=tensor_input,
        display_gray=display_gray,
        original_size=original_size,
        working_size=size,
        crop_box=crop_box,
        stages=stages,
        content_box=content_box,
    )


def quality_report(display_gray: np.ndarray) -> dict:
    """Cheap objective quality metrics surfaced next to the diagnosis.

    A clinician should be able to see *why* a prediction was low confidence,
    and image quality is the most common reason.
    """
    content = display_gray[display_gray > 0]
    if content.size == 0:
        content = display_gray.reshape(-1)

    # Variance of Laplacian is the standard no-reference sharpness proxy.
    sharpness = float(cv2.Laplacian(display_gray, cv2.CV_64F).var())
    contrast = float(content.std())
    brightness = float(content.mean())

    # Saturation at either end of the range means lost diagnostic detail.
    clipped_low = float((content <= 2).mean())
    clipped_high = float((content >= 253).mean())

    notes: list[str] = []
    if sharpness < 40:
        notes.append("Image appears soft — fine trabecular detail may be lost.")
    if contrast < 28:
        notes.append("Low contrast — grading confidence may be reduced.")
    if brightness < 45:
        notes.append("Underexposed radiograph.")
    elif brightness > 215:
        notes.append("Overexposed radiograph.")
    if clipped_high > 0.12:
        notes.append("Significant highlight clipping detected.")

    # Map the three metrics onto a 0-100 score with plateaus at clinically
    # adequate values, so a good image is not penalised for being excellent.
    score = (
        min(sharpness / 120.0, 1.0) * 45.0
        + min(contrast / 60.0, 1.0) * 35.0
        + (1.0 - min(abs(brightness - 128.0) / 128.0, 1.0)) * 20.0
    )
    score *= 1.0 - min(clipped_low * 0.3 + clipped_high * 0.5, 0.35)

    return {
        "score": round(max(0.0, min(100.0, score)), 1),
        "sharpness": round(sharpness, 2),
        "contrast": round(contrast, 2),
        "brightness": round(brightness, 2),
        "notes": notes,
    }
