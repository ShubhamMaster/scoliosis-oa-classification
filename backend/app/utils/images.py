"""Image encoding helpers shared by the inference pipeline and the API."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np

# WebP at q=88 is roughly a third the size of an equivalent PNG for these
# images, which is what keeps the inline result payload small enough to render
# with no follow-up network request.
_WEBP_PARAMS = [int(cv2.IMWRITE_WEBP_QUALITY), 88]
_PNG_PARAMS = [int(cv2.IMWRITE_PNG_COMPRESSION), 6]


def encode_webp(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".webp", image, _WEBP_PARAMS)
    if not ok:  # pragma: no cover - only on a broken OpenCV build
        ok, buffer = cv2.imencode(".png", image, _PNG_PARAMS)
        if not ok:
            raise RuntimeError("Failed to encode image.")
    return buffer.tobytes()


def to_data_uri(image: np.ndarray) -> str:
    """Inline an image in the JSON response so the UI paints with no extra fetch."""
    payload = base64.b64encode(encode_webp(image)).decode("ascii")
    return f"data:image/webp;base64,{payload}"


def save_image(image: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_webp(image))
    return path


def thumbnail(gray: np.ndarray, size: int = 96) -> np.ndarray:
    height, width = gray.shape[:2]
    scale = size / max(height, width)
    return cv2.resize(
        gray,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
