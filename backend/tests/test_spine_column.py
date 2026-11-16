"""Spinal-column tracing from a probability map, and the "no spine, no measurement" rule."""

import cv2
import numpy as np
import pytest

from app.config import settings
from app.ml.spine_column import CHECKPOINT_NAME, cobb_from_centreline, trace_from_probability


def _column_map(curve_px: float, height: int = 80, width: int = 80) -> np.ndarray:
    prob = np.zeros((height, width), np.float32)
    for y in range(8, 72):
        centre = 40 + curve_px * np.sin((y - 8) / 64 * np.pi)
        prob[y, int(centre) - 3 : int(centre) + 4] = 0.95
    return prob


def test_straight_column_gives_a_vertical_centreline_and_no_angle():
    trace = trace_from_probability(_column_map(0.0))
    assert trace.found and trace.confidence > 0.8
    xs = [p["x"] for p in trace.centreline]
    assert max(xs) - min(xs) < 0.02
    assert trace.angle_deg < 3.0
    assert all(left["x"] < right["x"] for left, right in zip(trace.left_edge, trace.right_edge))


def test_curved_column_gives_an_angle_and_an_apex_at_the_bend():
    trace = trace_from_probability(_column_map(12.0))
    assert trace.found and trace.angle_deg > 25.0
    assert 0.35 < trace.apex["y"] < 0.65 and trace.apex["x"] > 0.55


def test_small_blobs_are_not_a_column():
    prob = np.zeros((80, 80), np.float32)
    prob[10:16, 30:36] = 0.9
    assert not trace_from_probability(prob).found
    assert not trace_from_probability(np.zeros((80, 80), np.float32)).found


def test_cobb_from_centreline_matches_a_known_bend():
    ys = np.arange(0, 100, dtype=np.float64)
    # two straight segments meeting at 30 degrees
    xs = np.where(ys < 50, 0.0, (ys - 50) * np.tan(np.radians(30)))
    assert abs(cobb_from_centreline(xs, ys, sigma_rows=1.0) - 30.0) < 3.0


@pytest.mark.skipif(not (settings.weights_dir / CHECKPOINT_NAME).exists(), reason="column network not trained")
def test_spine_without_a_findable_column_is_refused(monkeypatch):
    from app.ml.inference import analyse
    from app.ml.registry import registry
    from app.ml.scope_gate import UnsupportedImageError

    registry.load()
    monkeypatch.setattr(registry, "scope_gate", None)
    # high-contrast blotches: readable, but with nothing resembling a spinal column
    noise = np.random.default_rng(3).integers(0, 255, (10, 8), dtype=np.uint8)
    raw = cv2.imencode(".png", cv2.resize(noise, (300, 400), interpolation=cv2.INTER_CUBIC))[1].tobytes()
    with pytest.raises(UnsupportedImageError) as caught:
        analyse(raw, filename="x.png", forced_region="spine", explain=False)
    assert caught.value.reason == "spine_not_visible"
