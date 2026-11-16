"""Learned spinal-column localisation — where the markings on a spine report come from.

The weights-free geometric trace (`cobb.py`) guesses the midline from brightness alone and is
easily pulled off the spine by the heart shadow, the pelvis, bowel gas or a white film border.
This module replaces the *drawn* midline with a learned one: a small segmentation network
(MobileNetV3-small encoder + feature-pyramid decoder, ~1.1 M parameters, ~15 ms on CPU) trained
on the per-vertebra outlines of Spinal-AI2024 predicts the vertebral column as a mask, and the
centreline, column edges, apex and a centreline-tangent Cobb estimate are read off that mask.

It is optional: with no `weights/spine_column.pt` the report falls back to the geometric trace.
Trained by `ml/train_spine_column.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

CHECKPOINT_NAME = "spine_column.pt"
OUTPUT_STRIDE = 4

# (feature index, channels) taps of torchvision's mobilenet_v3_small at strides 4, 8, 16, 32
_TAPS = ((1, 16), (3, 24), (8, 48), (12, 576))


class SpineColumnNet(nn.Module):
    """Encoder-decoder that outputs vertebral-column logits at 1/4 of the input resolution."""

    def __init__(self, *, pretrained: bool = True, width: int = 48) -> None:
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = models.mobilenet_v3_small(weights=weights).features
        self.lateral = nn.ModuleList(nn.Conv2d(channels, width, 1) for _, channels in _TAPS)
        self.smooth = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
            for _ in _TAPS
        )
        self.head = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        taps = {index for index, _ in _TAPS}
        pyramid = []
        for index, block in enumerate(self.features):
            x = block(x)
            if index in taps:
                pyramid.append(x)
        top = None
        for level in range(len(pyramid) - 1, -1, -1):
            lateral = self.lateral[level](pyramid[level])
            if top is not None:
                lateral = lateral + F.interpolate(top, size=lateral.shape[-2:], mode="bilinear", align_corners=False)
            top = self.smooth[level](lateral)
        return self.head(top)


@dataclass
class ColumnTrace:
    """Spinal column read off the predicted mask, in coordinates normalised to the square image."""

    found: bool
    confidence: float = 0.0
    centreline: list[dict] = field(default_factory=list)   # [{x, y}] top to bottom
    left_edge: list[dict] = field(default_factory=list)
    right_edge: list[dict] = field(default_factory=list)
    apex: dict | None = None
    angle_deg: float | None = None                          # centreline-tangent Cobb estimate
    extent: tuple[float, float] | None = None               # (y_top, y_bottom)


def _gaussian_smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(values) < 3:
        return values
    radius = max(1, int(round(3 * sigma)))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(values, radius, mode="edge"), kernel, mode="valid")


def cobb_from_centreline(xs: np.ndarray, ys: np.ndarray, *, sigma_rows: float = 3.0, trim: float = 0.05) -> float:
    """Largest angle between consecutive extreme tangents of the centreline (major curve)."""
    if len(xs) < 12:
        return 0.0
    smooth = _gaussian_smooth(xs.astype(np.float64), sigma_rows)
    tangent = np.degrees(np.arctan2(np.gradient(smooth), np.maximum(np.gradient(ys.astype(np.float64)), 1e-6)))
    margin = max(1, int(len(tangent) * trim))
    tangent = tangent[margin:-margin]
    turning = [
        i for i in range(1, len(tangent) - 1)
        if (tangent[i] - tangent[i - 1]) * (tangent[i + 1] - tangent[i]) < 0
    ]
    extrema = [0, *turning, len(tangent) - 1]
    return float(max((abs(tangent[b] - tangent[a]) for a, b in zip(extrema[:-1], extrema[1:])), default=0.0))


def trace_from_probability(
    prob: np.ndarray,
    *,
    threshold: float = 0.5,
    min_extent: float = 0.25,
    sigma_rows: float = 3.0,
) -> ColumnTrace:
    """Turn a column probability map (H x W, values 0-1) into centreline, edges, apex and angle."""
    height, width = prob.shape
    mask = (prob >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return ColumnTrace(found=False)
    # The column is the tallest connected blob; smaller islands are false positives.
    tallest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_HEIGHT]))
    column = labels == tallest
    rows = np.where(column.any(axis=1))[0]
    if len(rows) < max(8, int(min_extent * height)):
        return ColumnTrace(found=False)

    weights = prob * column
    columns_index = np.arange(width, dtype=np.float64)
    ys = np.arange(rows[0], rows[-1] + 1)
    centre = np.full(len(ys), np.nan)
    left = np.full(len(ys), np.nan)
    right = np.full(len(ys), np.nan)
    for i, y in enumerate(ys):
        mass = weights[y].sum()
        if mass > 1e-6:
            centre[i] = float((weights[y] * columns_index).sum() / mass)
            inside = np.where(column[y])[0]
            left[i], right[i] = inside[0], inside[-1] + 1
    valid = ~np.isnan(centre)
    for series in (centre, left, right):                       # bridge the odd empty row
        series[~valid] = np.interp(ys[~valid], ys[valid], series[valid])

    centre = _gaussian_smooth(centre + 0.5, sigma_rows)
    left = _gaussian_smooth(left, sigma_rows)
    right = _gaussian_smooth(right, sigma_rows)

    angle = cobb_from_centreline(centre, ys.astype(np.float64), sigma_rows=sigma_rows)

    # Apex: greatest lateral deviation from the chord joining the two ends of the column.
    start = np.array([centre[0], ys[0]], dtype=np.float64)
    end = np.array([centre[-1], ys[-1]], dtype=np.float64)
    span = end - start
    deviation = np.abs(span[0] * (start[1] - ys) - (start[0] - centre) * span[1]) / (np.hypot(*span) or 1.0)
    apex_index = int(np.argmax(deviation))

    def points(xs: np.ndarray) -> list[dict]:
        step = max(1, len(ys) // 64)
        return [
            {"x": round(float(x / width), 4), "y": round(float((y + 0.5) / height), 4)}
            for x, y in zip(xs[::step], ys[::step])
        ]

    confidence = float(prob[column].mean()) * min(1.0, len(rows) / (0.5 * height))
    return ColumnTrace(
        found=True,
        confidence=round(confidence, 3),
        centreline=points(centre),
        left_edge=points(left),
        right_edge=points(right),
        apex={
            "x": round(float(centre[apex_index] / width), 4),
            "y": round(float((ys[apex_index] + 0.5) / height), 4),
            "deviation_px": round(float(deviation[apex_index] * OUTPUT_STRIDE), 2),
        },
        angle_deg=round(angle, 1),
        extent=(round(float(ys[0] / height), 4), round(float((ys[-1] + 1) / height), 4)),
    )


@torch.inference_mode()
def predict_probability(model: SpineColumnNet, tensor: torch.Tensor) -> np.ndarray:
    """Column probability at 1/4 resolution, averaged with the mirrored image for stability."""
    logits = model(tensor)
    mirrored = torch.flip(model(torch.flip(tensor, dims=[3])), dims=[3])
    return torch.sigmoid((logits + mirrored) / 2)[0, 0].cpu().numpy()
