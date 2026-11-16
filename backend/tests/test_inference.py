"""Pipeline tests against the real trained checkpoints (skipped if not installed)."""

import pytest

from app.config import settings

pytestmark = pytest.mark.skipif(
    not all(
        (settings.weights_dir / name).exists()
        for name in ("knee_osteoarthritis.pt", "spine_scoliosis.pt", "region_router.pt")
    ),
    reason="trained weights not installed — run scripts/install_weights.py",
)


@pytest.fixture(scope="module")
def registry():
    from app.ml.registry import registry as reg

    reg.load()
    return reg


@pytest.fixture()
def no_gate(registry, monkeypatch):
    """The drawn test image is (correctly) out of scope; these tests exercise the stages after the gate."""
    monkeypatch.setattr(registry, "scope_gate", None)
    monkeypatch.setattr(registry, "column_model", None)   # the drawn image has no real spine


def test_every_network_is_calibrated_with_its_own_input_size(registry):
    assert registry.info["knee"].calibrated and registry.info["knee"].image_size in (224, 384)
    assert registry.info["spine"].calibrated and registry.info["spine"].image_size == 320
    assert registry.info["spine"].with_angle_head
    assert registry.router_info.calibrated and registry.router_info.image_size == 224


def test_forced_spine_scan_reports_cobb_and_probabilities(registry, no_gate, png_bytes):
    from app.ml.inference import analyse

    report = analyse(png_bytes, filename="t.png", forced_region="spine", explain=False)
    assert report["region"]["code"] == "spine" and report["region"]["source"] == "user"
    assert report["model"]["calibrated"] is True
    assert report["cobb"]["method"] == "model"
    assert abs(sum(p["probability"] for p in report["prediction"]["probabilities"]) - 1) < 1e-3
    assert {"preprocess", "route", "gate", "classify", "measure"} <= set(report["pipeline"]["timings_ms"])
    assert report["scope"] is None and any("scope gate is not installed" in n for n in report["notes"])
    if registry.has("spine_detect"):
        assert report["spine_screening"]["predicted_code"] in {"normal", "scoliosis", "spondylolisthesis"}


def test_knee_scan_has_gradcam_and_five_grades(registry, no_gate, png_bytes):
    from app.ml.inference import analyse

    report = analyse(png_bytes, filename="t.png", forced_region="knee", explain=True)
    assert len(report["prediction"]["probabilities"]) == 5
    assert report["explainability"]["enabled"] and report["images"]["heatmap"]
    assert report["cobb"] is None and report["spine_screening"] is None


def test_knee_grade_is_a_soft_vote_of_the_installed_ensemble(registry, no_gate, png_bytes):
    from app.ml.inference import analyse

    if not registry.ensembles.get("knee"):
        pytest.skip("knee ensemble not installed")
    report = analyse(png_bytes, filename="t.png", forced_region="knee", explain=False)
    ensemble = report["model"]["ensemble"]
    assert ensemble["size"] == len(registry.ensembles["knee"]) + 1 >= 2
    assert 0.0 < ensemble["agreement"] <= 1.0
    probabilities = [p["probability"] for p in report["prediction"]["probabilities"]]
    assert abs(sum(probabilities) - 1) < 1e-3
    # the reported grade is the argmax of the averaged distribution
    assert report["prediction"]["classifier_grade_code"] == max(
        report["prediction"]["probabilities"], key=lambda p: p["probability"]
    )["code"]


def test_single_network_is_used_when_the_ensemble_is_absent(registry, no_gate, png_bytes, monkeypatch):
    from app.ml.inference import analyse

    monkeypatch.setattr(registry, "ensembles", {})
    report = analyse(png_bytes, filename="t.png", forced_region="knee", explain=False)
    assert report["model"]["ensemble"] is None


def test_spine_branch_has_no_ensemble(registry, no_gate, png_bytes):
    from app.ml.inference import analyse

    report = analyse(png_bytes, filename="t.png", forced_region="spine", explain=False)
    assert report["model"]["ensemble"] is None


def test_spine_band_is_read_from_the_regressed_angle(registry, no_gate, png_bytes):
    from app.ml.grading import severity_for_angle
    from app.ml.inference import analyse

    report = analyse(png_bytes, filename="t.png", forced_region="spine", explain=False)
    assert report["prediction"]["source"] == "cobb_angle_model"
    assert report["prediction"]["grade_code"] == severity_for_angle(report["cobb"]["angle_deg"]).code
    bands = report["cobb"]["band_probabilities"]
    assert abs(sum(b["probability"] for b in bands) - 1) < 1e-2
    assert report["clinical"]["held_out_accuracy"]["band_from_angle"] > 0.8


def test_knee_report_carries_group_and_oa_decision_consistent_with_the_grade(registry, no_gate, png_bytes):
    from app.ml.inference import analyse

    report = analyse(png_bytes, filename="t.png", forced_region="knee", explain=False)
    clinical, grade = report["clinical"], report["prediction"]["grade_code"]
    assert grade in next(g for g in clinical["groups"] if g["code"] == clinical["group_code"])["grade_codes"]
    assert clinical["oa_present"] == (grade in {"kl2", "kl3", "kl4"})
    assert abs(sum(g["probability"] for g in clinical["groups"]) - 1) < 1e-2
    accuracy = clinical["held_out_accuracy"]
    assert accuracy["oa_detection"] >= accuracy["severity_group"] >= accuracy["exact_grade"]
