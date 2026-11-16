from app.ml.cobb import CobbEstimate, reconcile


def _estimate(angle: float, confidence: float) -> CobbEstimate:
    return CobbEstimate(angle_deg=angle, method="geometric", confidence=confidence, midline=[], apex=None, notes=[])


def test_trained_model_angle_wins_and_large_disagreement_is_flagged():
    angle, method, notes = reconcile(30.0, _estimate(10.0, 0.8), model_is_trained=True)
    assert (angle, method) == (30.0, "model")
    assert any("disagree" in n for n in notes)


def test_disagreement_is_not_flagged_when_trace_confidence_is_low():
    _, _, notes = reconcile(30.0, _estimate(10.0, 0.3), model_is_trained=True)
    assert not any("disagree" in n for n in notes)


def test_untrained_model_falls_back_to_geometric_trace():
    angle, method, _ = reconcile(None, _estimate(17.0, 0.9), model_is_trained=False)
    assert (angle, method) == (17.0, "geometric")
