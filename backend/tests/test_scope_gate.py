"""The input gate must refuse anything that is not a spine or knee radiograph."""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import settings
from app.ml.scope_gate import GATE_FILENAME, UnsupportedImageError

pytestmark = pytest.mark.skipif(
    not (settings.weights_dir / GATE_FILENAME).exists(),
    reason="scope gate not fitted — run scripts/fit_scope_gate.py",
)

# Optional: the experiments data directory, for the acceptance checks on real radiographs.
DATA = Path(os.environ.get("ORTHOSCAN_TEST_DATA", settings.weights_dir.parent / "research" / "data"))


def _png(array: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", array)
    assert ok
    return buffer.tobytes()


@pytest.fixture(scope="module")
def analyse():
    from app.ml.inference import analyse as run
    from app.ml.registry import registry

    registry.load()
    assert registry.scope_gate is not None, "gate file present but not loaded (router mismatch?)"
    return run


def _colour_photo() -> bytes:
    rng = np.random.default_rng(0)
    image = np.zeros((300, 400, 3), np.uint8)
    image[:150] = (200, 140, 60)                      # sky
    image[150:] = (40, 150, 60)                       # grass
    for _ in range(12):
        centre = (int(rng.integers(0, 400)), int(rng.integers(0, 300)))
        colour = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.circle(image, centre, int(rng.integers(10, 50)), colour, -1)
    return _png(image)


OUT_OF_SCOPE = {
    "drawn cartoon spine": None,  # filled from the shared fixture below
    "random noise": _png(np.random.default_rng(1).integers(0, 255, (300, 300), dtype=np.uint8)),
    "blank image": _png(np.full((300, 300), 128, np.uint8)),
    "colour photo": _colour_photo(),
}


@pytest.mark.parametrize("name", list(OUT_OF_SCOPE))
def test_out_of_scope_images_are_rejected_before_grading(analyse, png_bytes, name):
    raw = OUT_OF_SCOPE[name] or png_bytes
    with pytest.raises(UnsupportedImageError) as caught:
        analyse(raw, filename="x.png", explain=False)
    detail = caught.value.to_detail()
    assert detail["code"] == "unsupported_image"
    assert detail["title"] and detail["message"]
    if name == "blank image":
        # caught by the readability check before any network runs
        assert detail["reason"] == "unreadable" and detail["detail"] == "blank"
    else:
        assert detail["gate"]["accepted"] is False and detail["gate"]["score"] > 1.0


def test_forcing_a_region_does_not_bypass_the_gate(analyse, png_bytes):
    for region in ("spine", "knee"):
        with pytest.raises(UnsupportedImageError):
            analyse(png_bytes, filename="x.png", forced_region=region, explain=False)


def test_api_returns_422_and_stores_nothing(client, png_bytes):
    import io

    before = client.get("/api/scans/stats").json()["total"]
    response = client.post(
        "/api/analyze", files={"file": ("cartoon.png", io.BytesIO(png_bytes), "image/png")}
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "unsupported_image"
    assert client.get("/api/scans/stats").json()["total"] == before


@pytest.mark.skipif(not (DATA / "knee" / "test").is_dir(), reason="experiments data not available")
def test_real_radiographs_are_accepted_and_wrong_region_is_refused(analyse):
    knees = sorted((DATA / "knee" / "test").rglob("*.png"))[::40][:25]
    accepted = 0
    for path in knees:
        try:
            report = analyse(path.read_bytes(), filename=path.name, explain=False)
        except UnsupportedImageError:
            continue
        accepted += 1
        assert report["region"]["code"] == "knee" and report["scope"]["accepted"]
    assert accepted >= len(knees) - 1          # calibrated to keep 99.5 % of genuine knee films

    with pytest.raises(UnsupportedImageError) as caught:
        analyse(knees[0].read_bytes(), filename="k.png", forced_region="spine", explain=False)
    assert caught.value.reason in {"region_mismatch", "unsupported_anatomy"}
