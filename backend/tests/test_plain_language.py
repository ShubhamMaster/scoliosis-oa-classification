from app.ml import plain_language


def test_spine_explanation_states_angle_meaning_and_limits():
    out = plain_language.explain(
        region="spine",
        grade_code="moderate",
        cobb={"angle_deg": 31.4},
        clinical={"held_out_accuracy": {"band_from_angle": 0.8655, "angle_mae_deg": 2.62}},
        screening={"predicted_code": "scoliosis"},
    )
    text = " ".join(p["text"] for p in out["points"])
    assert "31 degrees" in text and "moderate" in text.lower()
    assert "87%" in text and "computer-generated" in text
    assert out["headline"] and out["next_step"] and "doctor" in out["reminder"]


def test_knee_explanation_reports_both_accuracy_levels():
    out = plain_language.explain(
        region="knee",
        grade_code="kl3",
        cobb=None,
        clinical={"oa_present": True, "held_out_accuracy": {"oa_detection": 0.8521, "exact_grade": 0.6763}},
        screening=None,
    )
    text = " ".join(p["text"] for p in out["points"])
    assert "85%" in text and "68%" in text
    assert "osteoarthritis" in out["headline"].lower()


def test_spondylolisthesis_is_mentioned_when_screening_suggests_it():
    out = plain_language.explain(
        region="spine", grade_code="normal", cobb={"angle_deg": 4.0}, clinical=None,
        screening={"predicted_code": "spondylolisthesis"},
    )
    assert any("slipped" in p["text"] for p in out["points"])
