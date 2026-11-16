"""Structural checks on the raw upload, run before any network sees it.

Two things a classifier cannot tell the user but simple image statistics can:

* the picture is **unreadable** — too small, blank, almost black or washed out;
* the picture contains **several radiographs side by side** (a before/after pair, a frontal and
  a lateral view in one file). Grading such a collage as if it were one film is meaningless, so
  the user is asked to upload one view at a time.

Everything here is deterministic and costs a few milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MIN_SIDE_PX = 96


@dataclass
class ReadabilityIssue:
    code: str          # too_small | blank | too_dark | overexposed
    message: str


def readability_issue(gray: np.ndarray) -> ReadabilityIssue | None:
    """Return why the image cannot be read at all, or None if it can."""
    height, width = gray.shape
    if min(height, width) < MIN_SIDE_PX:
        return ReadabilityIssue(
            "too_small",
            f"The image is only {width} x {height} pixels, which is too small to read. "
            "Upload the original X-ray image rather than a thumbnail.",
        )
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    mean, spread = float(small.mean()), float(small.std())
    low, high = np.percentile(small, [2, 98])
    if spread < 6.0 or (high - low) < 18.0:
        return ReadabilityIssue(
            "blank",
            "The image is blank or almost one flat shade - no anatomy is visible. "
            "Check that the right file was uploaded.",
        )
    if mean < 14.0 and high < 60.0:
        return ReadabilityIssue(
            "too_dark",
            "The X-ray is too dark to read - almost nothing is visible. "
            "Upload a brighter copy or the original image.",
        )
    if mean > 242.0 and low > 200.0:
        return ReadabilityIssue(
            "overexposed",
            "The image is almost completely white - no anatomy is visible. "
            "Upload a better exposed copy or the original image.",
        )
    return None


def _has_content(block: np.ndarray) -> bool:
    """A panel holds anatomy if it is wide enough and most of its columns vary along their length.

    Padding bars and film borders are flat from top to bottom, however bright or dark they are,
    so they never count as a panel.
    """
    if block.shape[1] < 0.18 * 512:
        return False
    return float((block.std(axis=0) > 14.0).mean()) > 0.6


def _vertical_separators(image: np.ndarray) -> list[int]:
    """Columns where one radiograph ends and another begins (image is 512 px wide).

    A separator is either a full-height flat stripe (the gap or rule between two films) or a
    full-height straight edge where every row steps the same way (two films butted together).
    Either way there must be real image content on both sides.
    """
    height, width = image.shape
    lo, hi = int(0.18 * width), int(0.82 * width)
    found: list[int] = []

    # (a) flat stripe: far less variation down the column than a typical column of this image
    col_std = image.std(axis=0)
    flat = col_std < max(5.0, 0.18 * float(np.median(col_std)))
    min_run = max(2, int(0.005 * width))
    x = lo
    while x < hi:
        if flat[x]:
            end = x
            while end < hi and flat[end]:
                end += 1
            if end - x >= min_run and _has_content(image[:, :x]) and _has_content(image[:, end:]):
                found.append((x + end) // 2)
            x = end
        else:
            x += 1

    # (b) straight full-height edge: nearly every row steps the same way at this column
    if not found:
        smooth = cv2.GaussianBlur(image, (0, 0), 1.0)
        step = smooth[:, 4:] - smooth[:, :-4]
        agree = np.maximum((step > 24.0).mean(axis=0), (step < -24.0).mean(axis=0))
        index = np.arange(step.shape[1])
        column = int(np.argmax(np.where((index > lo) & (index < hi), agree, 0.0)))
        if agree[column] > 0.92:
            cut = column + 2
            if _has_content(image[:, :cut]) and _has_content(image[:, cut:]):
                found.append(cut)
    return found


def count_panels(gray: np.ndarray) -> int:
    """Number of separate radiographs placed side by side in the picture (1 = a normal upload).

    Only side-by-side layouts count. A horizontal seam is deliberately ignored: full-spine films
    are routinely stitched from an upper and a lower exposure, and that is still one radiograph.
    """
    image = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    return len(_vertical_separators(image)) + 1
