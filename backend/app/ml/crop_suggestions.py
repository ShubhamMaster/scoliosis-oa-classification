"""Finds the part of a rejected picture that *could* be analysed, and offers it to the user.

Real uploads are rarely the single tidy view the networks were trained on. Two cases dominate:

* a knee film that shows **both knees** (or a long view of the leg), while the knee network only
  knows a tight crop around one joint;
* a picture holding **several radiographs side by side**.

Instead of only refusing, this module proposes crops: each radiograph of a side-by-side picture,
and a joint-sized square for every knee it can find. Knees are found by sliding a window over the
film and asking the scope gate which windows look like the knee crops the network was trained on,
so a proposal is by construction something the system will accept. The user picks one and it is
analysed like any other upload.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .image_checks import _vertical_separators

MAX_SUGGESTIONS = 4
# A window counts as a knee joint only if the gate finds it clearly typical. On real knee films
# joints score 0.58-0.92; the best window on hand, foot and spine films scores 0.93 or worse.
KNEE_WINDOW_LIMIT = 0.92


@dataclass
class Suggestion:
    box: tuple[float, float, float, float]   # x, y, width, height - normalised to the upload
    region: str                              # "knee" | "spine"
    label: str                               # button text
    score: float                             # scope-gate score of the crop (lower = more typical)

    def to_dict(self) -> dict:
        x, y, w, h = self.box
        return {
            "box": {"x": round(x, 4), "y": round(y, 4), "width": round(w, 4), "height": round(h, 4)},
            "region": self.region,
            "label": self.label,
            "score": round(self.score, 3),
        }


def _side(x_centre: float) -> str:
    return "left" if x_centre < 0.5 else "right"


def panel_boxes(gray: np.ndarray) -> list[tuple[float, float, float, float]]:
    """One box per radiograph when several sit side by side."""
    image = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    cuts = _vertical_separators(image)
    if not cuts:
        return []
    edges = [0, *cuts, 512]
    return [(a / 512, 0.0, (b - a) / 512, 1.0) for a, b in zip(edges[:-1], edges[1:]) if b - a > 40]


def window_grid(height: int, width: int) -> list[tuple[float, float, float, float]]:
    """Square windows over the picture at several sizes, overlapping by two thirds."""
    boxes = []
    short = min(height, width)
    for fraction in (0.30, 0.40, 0.52, 0.68, 0.88):
        side = fraction * short
        step = side / 3.0
        ys = np.arange(0, max(1.0, height - side + 1), step)
        xs = np.arange(0, max(1.0, width - side + 1), step)
        for y in ys:
            for x in xs:
                boxes.append((x / width, y / height, side / width, side / height))
    return boxes


def refine(box: tuple[float, float, float, float]) -> list[tuple[float, float, float, float]]:
    """Small shifts and rescalings around a promising window."""
    x, y, w, h = box
    out = []
    for scale in (0.85, 1.0, 1.15):
        for dx in (-0.15, 0.0, 0.15):
            for dy in (-0.15, 0.0, 0.15):
                nw, nh = w * scale, h * scale
                nx = float(np.clip(x + (w - nw) / 2 + dx * w, 0, 1 - nw)) if nw < 1 else 0.0
                ny = float(np.clip(y + (h - nh) / 2 + dy * h, 0, 1 - nh)) if nh < 1 else 0.0
                out.append((nx, ny, min(nw, 1.0), min(nh, 1.0)))
    return out


def crop_array(gray: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray | None:
    height, width = gray.shape
    x0, y0 = int(round(box[0] * width)), int(round(box[1] * height))
    x1, y1 = int(round((box[0] + box[2]) * width)), int(round((box[1] + box[3]) * height))
    crop = gray[max(0, y0) : min(height, y1), max(0, x0) : min(width, x1)]
    return crop if crop.shape[0] >= 48 and crop.shape[1] >= 48 else None


def _overlap(a, b) -> float:
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    return inter / max(1e-9, min(a[2] * a[3], b[2] * b[3]))


def _best_windows(gray, boxes, score_crops, *, region: str, limit: float, keep: int):
    """Score windows with the gate; return the best non-overlapping ones of `region` under `limit`."""
    crops, kept_boxes = [], []
    for box in boxes:
        crop = crop_array(gray, box)
        if crop is not None:
            crops.append(crop)
            kept_boxes.append(box)
    if not crops:
        return []
    scored = sorted(
        ((score, box) for (score, where), box in zip(score_crops(crops), kept_boxes)
         if where == region and score <= limit),
        key=lambda item: item[0],
    )
    chosen: list[tuple[float, tuple]] = []
    for score, box in scored:
        if all(_overlap(box, other) < 0.35 for _, other in chosen):
            chosen.append((score, box))
        if len(chosen) >= keep:
            break
    return chosen


def suggest(
    gray: np.ndarray,
    score_crops,
    *,
    search_knees: bool = True,
    tolerance: float = 1.0,
    knee_limit: float = KNEE_WINDOW_LIMIT,
) -> list[Suggestion]:
    """Return the parts of this picture that the scope gate would accept.

    `score_crops(list_of_gray_arrays)` returns `(gate score, nearest region)` per crop. Two kinds
    of candidate are tried: the individual radiographs of a side-by-side picture, and - when
    `search_knees` - joint-sized squares found by sliding a window over the film and letting the
    gate say which ones look like the knee crops the network was trained on.
    """
    found: list[Suggestion] = []

    panels = panel_boxes(gray)
    if panels:
        crops = [crop_array(gray, box) for box in panels]
        usable = [(box, crop) for box, crop in zip(panels, crops) if crop is not None]
        if usable:
            for (box, _), (score, region) in zip(usable, score_crops([crop for _, crop in usable])):
                if score <= tolerance:
                    found.append(Suggestion(box, region, "", score))

    if search_knees and not any(item.region == "knee" for item in found):
        # Slightly lenient first pass, then tighten around the winners.
        coarse = _best_windows(gray, window_grid(*gray.shape), score_crops,
                               region="knee", limit=knee_limit * 1.12, keep=2)
        for _, box in coarse:
            fine = _best_windows(gray, refine(box), score_crops, region="knee", limit=knee_limit, keep=1)
            if fine and all(_overlap(fine[0][1], other.box) < 0.35 for other in found):
                found.append(Suggestion(fine[0][1], "knee", "", fine[0][0]))

    found = sorted(found[:MAX_SUGGESTIONS], key=lambda item: item.box[0])
    for item in found:
        centre = item.box[0] + item.box[2] / 2
        twins = [other for other in found if other.region == item.region]
        where = f" on the {_side(centre)} of the picture" if len(twins) > 1 else ""
        noun = "spine X-ray" if item.region == "spine" else "knee"
        item.label = f"Analyse the {noun}{where}"
    return found
