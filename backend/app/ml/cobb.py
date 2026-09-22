"""Cobb angle estimation for the spine branch.

Two independent estimators are available and both are reported:

`model`
    The regression head of the trained spine network predicts the angle in
    degrees directly. This is the primary estimate once weights are trained.

`geometric`
    A classical, weights-free estimate that traces the spinal midline from the
    radiograph itself and measures the maximum tangent divergence along it —
    the same superior/inferior end-vertebra principle Cobb's method uses. It
    always runs, so it acts as a sanity check on the learned estimate and is
    the only estimate available before the model is trained.

Neither replaces a radiologist's manual measurement; they are screening aids.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CobbEstimate:
    angle_deg: float
    method: str
    confidence: float
    midline: list[dict]           # normalised polyline for the UI overlay
    apex: dict | None             # normalised point of maximum curvature
    notes: list[str]


def _extract_midline(gray: np.ndarray, samples: int = 40) -> np.ndarray | None:
    """Trace the spinal column centre as (x, y) points, top to bottom.

    Vertebral bodies are the brightest structure in the central third of a PA
    spinal radiograph, so an intensity-weighted centroid per horizontal band
    tracks the column reliably without landmark annotations.
    """
    height, width = gray.shape
    if height < 64 or width < 64:
        return None

    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=width * 0.01)

    # Restrict the search to the central 60% — ribs and arms sit outside it.
    left, right = int(width * 0.20), int(width * 0.80)
    band = blurred[:, left:right].astype(np.float32)

    step = max(1, height // samples)
    points: list[tuple[float, float]] = []
    for top in range(0, height - step + 1, step):
        row = band[top : top + step].mean(axis=0)
        # Keep only the upper intensity quartile so soft tissue does not drag
        # the centroid sideways.
        cutoff = float(np.percentile(row, 75))
        weights = np.clip(row - cutoff, 0, None)
        total = float(weights.sum())
        if total <= 1e-6:
            continue
        centroid = float((weights * np.arange(row.size)).sum() / total)
        points.append((left + centroid, top + step / 2.0))

    if len(points) < 8:
        return None
    return np.array(points, dtype=np.float32)


def _smooth_midline(points: np.ndarray, degree: int = 4) -> np.ndarray:
    """Fit a low-order polynomial x = f(y) to suppress per-row jitter."""
    ys, xs = points[:, 1], points[:, 0]
    degree = min(degree, max(1, len(points) - 2))
    coefficients = np.polyfit(ys, xs, degree)
    return np.stack([np.polyval(coefficients, ys), ys], axis=1).astype(np.float32)


def estimate_geometric(gray: np.ndarray) -> CobbEstimate:
    """Measure curvature from the image alone — no trained weights required."""
    notes: list[str] = []
    raw = _extract_midline(gray)
    if raw is None:
        return CobbEstimate(
            angle_deg=0.0,
            method="geometric",
            confidence=0.0,
            midline=[],
            apex=None,
            notes=["Spinal midline could not be traced from this image."],
        )

    height, width = gray.shape
    smooth = _smooth_midline(raw)

    # Residual between the raw trace and the fitted curve tells us how much to
    # trust the result: a clean spine tracks the polynomial closely.
    residual = float(np.sqrt(((raw[:, 0] - smooth[:, 0]) ** 2).mean()))
    fit_quality = float(np.clip(1.0 - residual / (width * 0.045), 0.0, 1.0))
    if fit_quality < 0.45:
        notes.append("Midline trace was noisy — treat the geometric angle as indicative only.")

    # Tangent angle from vertical at each sampled level.
    dx = np.gradient(smooth[:, 0])
    dy = np.gradient(smooth[:, 1])
    tangents = np.degrees(np.arctan2(dx, np.where(np.abs(dy) < 1e-6, 1e-6, dy)))

    # Ignore the top/bottom 10%: polynomial fits are least reliable at the ends.
    margin = max(1, int(len(tangents) * 0.10))
    core = tangents[margin:-margin] if len(tangents) > 2 * margin + 2 else tangents

    upper_idx = int(np.argmax(core))
    lower_idx = int(np.argmin(core))
    angle = float(abs(core[upper_idx] - core[lower_idx]))
    # The two end vertebrae of a genuine curve sit apart along the spine.
    if abs(upper_idx - lower_idx) < max(2, len(core) // 8):
        angle *= 0.5
        notes.append("End-vertebra levels were close together; angle damped accordingly.")

    angle = float(np.clip(angle, 0.0, 90.0))

    # The apex is the level of greatest lateral deviation from the chord
    # joining the first and last midline points.
    chord_start, chord_end = smooth[0], smooth[-1]
    span = chord_end - chord_start
    span_len = float(np.hypot(*span)) or 1.0
    deviations = np.abs(
        (span[0] * (chord_start[1] - smooth[:, 1]) - (chord_start[0] - smooth[:, 0]) * span[1])
        / span_len
    )
    apex_idx = int(np.argmax(deviations))

    return CobbEstimate(
        angle_deg=round(angle, 1),
        method="geometric",
        confidence=round(fit_quality, 3),
        midline=[
            {"x": round(float(p[0] / width), 4), "y": round(float(p[1] / height), 4)}
            for p in smooth
        ],
        apex={
            "x": round(float(smooth[apex_idx][0] / width), 4),
            "y": round(float(smooth[apex_idx][1] / height), 4),
            "deviation_px": round(float(deviations[apex_idx]), 2),
        },
        notes=notes,
    )


def reconcile(
    model_angle: float | None,
    geometric: CobbEstimate,
    *,
    model_is_trained: bool,
) -> tuple[float, str, list[str]]:
    """Combine the two estimators into the single angle shown to the clinician.

    Returns `(angle, method, notes)`. The trained regression head wins when it
    is available; the geometric trace is used to flag disagreement rather than
    to silently average it away.
    """
    notes: list[str] = list(geometric.notes)

    if model_angle is None or not model_is_trained:
        return geometric.angle_deg, "geometric", notes

    delta = abs(model_angle - geometric.angle_deg)
    if delta > 12.0 and geometric.confidence >= 0.5:
        notes.append(
            f"Model regression ({model_angle:.1f} deg) and geometric trace "
            f"({geometric.angle_deg:.1f} deg) disagree by {delta:.1f} deg — "
            "manual Cobb measurement is advised."
        )
    return round(float(model_angle), 1), "model", notes
