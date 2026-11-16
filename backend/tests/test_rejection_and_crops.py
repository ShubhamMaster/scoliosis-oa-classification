"""Rejection wording and crop suggestions (no networks needed: the gate is faked)."""

import numpy as np

from app.ml import crop_suggestions, rejection
from app.ml.describer import LABELS, Description
from app.ml.scope_gate import GateDecision


def _decision(colourfulness: float = 0.0) -> GateDecision:
    return GateDecision(False, 1.4, 1.0, "spine_synthetic", "spine", {"router": 1.4, "imagenet": 1.4}, colourfulness)


def _description(label: str, confidence: float = 0.9) -> Description:
    name, kind = LABELS[label]
    return Description(label, name, kind, confidence, confidence >= 0.55, [])


def test_other_body_part_is_named():
    detail = rejection.out_of_scope(_decision(), _description("hand")).to_detail()
    assert detail["reason"] == "other_body_part"
    assert "hand" in detail["title"].lower() and "hand" in detail["message"].lower()
    assert detail["detected"]["label"] == "hand"


def test_photo_and_scan_and_lateral_get_their_own_reasons():
    assert rejection.out_of_scope(_decision(), _description("photo")).reason == "not_radiograph"
    assert rejection.out_of_scope(_decision(), _description("ct_mri")).reason == "other_modality"
    lateral = rejection.out_of_scope(_decision(), _description("spine_lateral"))
    assert lateral.reason == "unsupported_view" and "front view" in lateral.message


def test_in_scope_looking_but_rejected_image_explains_why():
    error = rejection.out_of_scope(_decision(), _description("knee"))
    assert error.reason == "unclear_radiograph"
    assert "single knee" in error.message


def test_unsure_describer_does_not_assert_a_name():
    error = rejection.out_of_scope(_decision(), _description("hand", confidence=0.3))
    assert error.reason == "unsupported_anatomy" and "might be" in error.message
    assert rejection.out_of_scope(_decision(colourfulness=0.4), None).reason == "not_radiograph"


def test_multiple_images_and_unreadable_messages():
    assert "2 X-ray" in rejection.multiple_images(2).message
    error = rejection.unreadable("too_dark", "The X-ray is too dark to read.")
    assert error.reason == "unreadable" and error.to_detail()["detail"] == "too_dark" and error.to_detail()["gate"] is None


def test_window_search_returns_only_windows_the_gate_calls_a_knee():
    gray = np.zeros((400, 800), np.uint8)
    gray[150:300, 150:300] = 200          # "knee" on the left
    gray[150:300, 520:670] = 120          # "knee" on the right

    def fake_gate(crops):
        # a crop is a typical knee when a bright square fills most of it
        out = []
        for crop in crops:
            filled = float((crop > 60).mean())
            out.append((1.5 - filled, "knee"))
        return out

    found = crop_suggestions.suggest(gray, fake_gate, knee_limit=0.75)
    assert len(found) == 2
    assert found[0].box[0] < found[1].box[0]
    assert "left" in found[0].label and "right" in found[1].label
    assert all(item.region == "knee" and item.score <= 0.75 for item in found)


def test_nothing_is_suggested_when_the_gate_rejects_every_window():
    gray = np.random.default_rng(0).integers(0, 255, (300, 300), dtype=np.uint8)
    assert crop_suggestions.suggest(gray, lambda crops: [(1.6, "knee")] * len(crops)) == []
