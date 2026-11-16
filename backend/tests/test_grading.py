from app.ml.grading import KNEE_OA_SCALE, SCOLIOSIS_SCALE, severity_for_angle


def test_cobb_band_boundaries_follow_srs_convention():
    assert severity_for_angle(0).code == "normal"
    assert severity_for_angle(9.9).code == "normal"
    assert severity_for_angle(10).code == "mild"
    assert severity_for_angle(24.9).code == "mild"
    assert severity_for_angle(25).code == "moderate"
    assert severity_for_angle(39.9).code == "moderate"
    assert severity_for_angle(40).code == "severe"
    assert severity_for_angle(95).code == "severe"


def test_scale_shapes_match_the_paper():
    assert SCOLIOSIS_SCALE.class_names == ["normal", "mild", "moderate", "severe"]
    assert KNEE_OA_SCALE.class_names == ["kl0", "kl1", "kl2", "kl3", "kl4"]


def test_knee_severity_groups_cover_every_grade_once():
    from app.ml.grading import KNEE_SEVERITY_GROUPS, knee_group_for

    covered = [code for group in KNEE_SEVERITY_GROUPS for code in group.grade_codes]
    assert sorted(covered) == KNEE_OA_SCALE.class_names
    assert knee_group_for("kl0").code == knee_group_for("kl1").code == "no_oa"
    assert knee_group_for("kl2").code == "mild_oa" and knee_group_for("kl4").code == "severe_oa"


def test_band_probabilities_follow_the_angle_and_its_uncertainty():
    from app.ml.grading import band_probabilities_from_angle

    centre = band_probabilities_from_angle(17.5, 3.65)      # middle of the mild band
    assert abs(sum(centre) - 1) < 1e-9 and centre[1] > 0.9
    edge = band_probabilities_from_angle(25.0, 3.65)        # exactly on the mild/moderate threshold
    assert abs(edge[1] - edge[2]) < 1e-6 and 0.45 < edge[1] < 0.55
    assert band_probabilities_from_angle(70.0, 3.65)[3] > 0.999
