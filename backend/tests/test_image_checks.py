"""Structural checks that run before any network: readability and side-by-side panels."""

import cv2
import numpy as np

from app.ml.image_checks import count_panels, readability_issue


def _textured(height: int, width: int, seed: int) -> np.ndarray:
    """Smooth random texture standing in for anatomy."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (height // 8, width // 8), dtype=np.uint8)
    return cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)


def test_readable_image_passes():
    assert readability_issue(_textured(400, 300, 0)) is None


def test_unreadable_images_get_a_specific_reason():
    assert readability_issue(np.full((400, 300), 128, np.uint8)).code == "blank"
    assert readability_issue(_textured(60, 60, 1)).code == "too_small"
    dark = (_textured(400, 300, 2).astype(np.float32) * 0.03).astype(np.uint8)
    assert readability_issue(dark).code in {"too_dark", "blank"}


def test_single_film_is_one_panel_even_with_padding_bars():
    film = _textured(500, 240, 3)
    padded = np.full((500, 500), 90, np.uint8)          # grey bars left and right, as in the training set
    padded[:, 130:370] = film
    assert count_panels(film) == 1
    assert count_panels(padded) == 1


def test_two_films_side_by_side_are_detected():
    gap = np.full((500, 12), 255, np.uint8)
    pair = np.hstack([_textured(500, 240, 4), gap, _textured(500, 240, 5)])
    assert count_panels(pair) == 2


def test_stitched_full_spine_film_is_still_one_radiograph():
    seam = np.full((6, 300), 255, np.uint8)
    stitched = np.vstack([_textured(300, 300, 6), seam, _textured(300, 300, 7)])
    assert count_panels(stitched) == 1
