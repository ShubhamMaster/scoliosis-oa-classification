"""Clinical grading scales — the single source of truth for both branches.

The frontend never hard-codes a grade label, threshold or colour: it reads all
of this from `GET /api/meta/scales`. Change a range here and the UI, the
report and the database labels all follow.

Scoliosis severity follows the Cobb angle convention used by the Scoliosis
Research Society. Knee osteoarthritis severity follows the Kellgren-Lawrence
(KL) five-point radiographic scale.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


# Severity tiers map onto the frontend's semantic colour tokens.
TONE_NORMAL = "normal"
TONE_MILD = "mild"
TONE_MODERATE = "moderate"
TONE_SEVERE = "severe"


@dataclass(frozen=True)
class GradeDefinition:
    """One class of one grading scale."""

    index: int
    code: str
    label: str
    short_label: str
    tone: str
    summary: str
    radiographic_findings: str
    recommendation: str
    # Inclusive lower bound / exclusive upper bound in degrees (scoliosis only).
    angle_min: float | None = None
    angle_max: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ScaleDefinition:
    """A complete grading scale for one body region."""

    key: str
    name: str
    body_region: str
    condition: str
    measurement: str
    reference: str
    grades: list[GradeDefinition] = field(default_factory=list)

    @property
    def class_names(self) -> list[str]:
        return [g.code for g in self.grades]

    @property
    def num_classes(self) -> int:
        return len(self.grades)

    def grade_at(self, index: int) -> GradeDefinition:
        return self.grades[index]

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "body_region": self.body_region,
            "condition": self.condition,
            "measurement": self.measurement,
            "reference": self.reference,
            "grades": [g.to_dict() for g in self.grades],
        }


# ---------------------------------------------------------------------------
# Scoliosis — Cobb angle
# ---------------------------------------------------------------------------
SCOLIOSIS_SCALE = ScaleDefinition(
    key="scoliosis",
    name="Cobb Angle Severity",
    body_region="spine",
    condition="Scoliosis",
    measurement="Cobb angle (degrees)",
    reference="Scoliosis Research Society curve magnitude convention",
    grades=[
        GradeDefinition(
            index=0,
            code="normal",
            label="No Scoliosis",
            short_label="Normal",
            tone=TONE_NORMAL,
            angle_min=0.0,
            angle_max=10.0,
            summary="Spinal curvature below the diagnostic threshold for scoliosis.",
            radiographic_findings=(
                "Coronal alignment within normal limits. Vertebral bodies symmetric, "
                "no significant lateral deviation of the spinal axis."
            ),
            recommendation=(
                "No scoliosis-specific intervention indicated. Routine postural screening "
                "is sufficient for growing adolescents."
            ),
        ),
        GradeDefinition(
            index=1,
            code="mild",
            label="Mild Scoliosis",
            short_label="Mild",
            tone=TONE_MILD,
            angle_min=10.0,
            angle_max=25.0,
            summary="Curvature between 10 and 24 degrees — the observation range.",
            radiographic_findings=(
                "Definite lateral curvature with early vertebral rotation. "
                "Rib asymmetry may be subtle or absent."
            ),
            recommendation=(
                "Clinical observation with repeat radiographs every 4-6 months during "
                "skeletal growth. Physiotherapy and scoliosis-specific exercise may be advised."
            ),
        ),
        GradeDefinition(
            index=2,
            code="moderate",
            label="Moderate Scoliosis",
            short_label="Moderate",
            tone=TONE_MODERATE,
            angle_min=25.0,
            angle_max=40.0,
            summary="Curvature between 25 and 39 degrees — the bracing range.",
            radiographic_findings=(
                "Pronounced lateral curvature with apparent vertebral rotation and "
                "asymmetric disc spaces at the apex of the curve."
            ),
            recommendation=(
                "Orthopaedic referral recommended. Bracing is commonly considered for "
                "skeletally immature patients to limit curve progression."
            ),
        ),
        GradeDefinition(
            index=3,
            code="severe",
            label="Severe Scoliosis",
            short_label="Severe",
            tone=TONE_SEVERE,
            angle_min=40.0,
            angle_max=None,
            summary="Curvature of 40 degrees or more — the surgical consultation range.",
            radiographic_findings=(
                "Marked structural curvature with significant vertebral rotation, "
                "trunk shift and rib cage deformity."
            ),
            recommendation=(
                "Prompt specialist orthopaedic consultation. Surgical correction is "
                "frequently evaluated at this magnitude, particularly with documented progression."
            ),
        ),
    ],
)


# ---------------------------------------------------------------------------
# Knee osteoarthritis — Kellgren-Lawrence
# ---------------------------------------------------------------------------
KNEE_OA_SCALE = ScaleDefinition(
    key="knee_oa",
    name="Kellgren-Lawrence Grade",
    body_region="knee",
    condition="Knee Osteoarthritis",
    measurement="KL grade (0-4)",
    reference="Kellgren & Lawrence radiographic classification of osteoarthritis",
    grades=[
        GradeDefinition(
            index=0,
            code="kl0",
            label="Grade 0 — None",
            short_label="KL 0",
            tone=TONE_NORMAL,
            summary="No radiographic features of osteoarthritis.",
            radiographic_findings=(
                "Joint space preserved. No osteophytes, no subchondral sclerosis, "
                "normal bone contour."
            ),
            recommendation=(
                "No osteoarthritis-directed treatment indicated. General joint health "
                "and weight management advice is appropriate."
            ),
        ),
        GradeDefinition(
            index=1,
            code="kl1",
            label="Grade 1 — Doubtful",
            short_label="KL 1",
            tone=TONE_NORMAL,
            summary="Doubtful joint space narrowing with possible osteophytic lipping.",
            radiographic_findings=(
                "Minute osteophytic lipping at the joint margin. Joint space narrowing "
                "is questionable rather than definite."
            ),
            recommendation=(
                "Not diagnostic of osteoarthritis on imaging alone. Correlate with symptoms; "
                "low-impact exercise and monitoring are reasonable."
            ),
        ),
        GradeDefinition(
            index=2,
            code="kl2",
            label="Grade 2 — Minimal",
            short_label="KL 2",
            tone=TONE_MILD,
            summary="Definite osteophytes with possible joint space narrowing.",
            radiographic_findings=(
                "Definite osteophytes present. Joint space narrowing may be present but "
                "is not marked. Subchondral bone largely preserved."
            ),
            recommendation=(
                "Earliest radiographic grade considered definite osteoarthritis. "
                "Physiotherapy, quadriceps strengthening and load management are first line."
            ),
        ),
        GradeDefinition(
            index=3,
            code="kl3",
            label="Grade 3 — Moderate",
            short_label="KL 3",
            tone=TONE_MODERATE,
            summary="Multiple osteophytes with definite joint space narrowing.",
            radiographic_findings=(
                "Moderate multiple osteophytes, definite joint space narrowing, "
                "some subchondral sclerosis and possible bone contour deformity."
            ),
            recommendation=(
                "Orthopaedic review advised. Structured physiotherapy, analgesia and "
                "activity modification; intra-articular options may be discussed."
            ),
        ),
        GradeDefinition(
            index=4,
            code="kl4",
            label="Grade 4 — Severe",
            short_label="KL 4",
            tone=TONE_SEVERE,
            summary="Large osteophytes with marked joint space narrowing.",
            radiographic_findings=(
                "Large osteophytes, marked joint space narrowing, severe subchondral "
                "sclerosis and definite deformity of the bone contour."
            ),
            recommendation=(
                "Specialist orthopaedic consultation recommended. Joint replacement is "
                "commonly evaluated at this stage alongside conservative management."
            ),
        ),
    ],
)


# ---------------------------------------------------------------------------
# Knee severity groups
# ---------------------------------------------------------------------------
# Radiographic osteoarthritis is conventionally defined as KL >= 2; KL 0 and KL 1
# ("doubtful") are both "no definite OA" and are the pair expert readers disagree on
# most. Reporting the group next to the exact grade gives the clinician the decision
# that matters (is there OA, and how severe) at a much higher reliability than the
# five-way grade.
KNEE_OA_THRESHOLD_INDEX = 2  # KL >= 2 means radiographic osteoarthritis


@dataclass(frozen=True)
class SeverityGroup:
    code: str
    label: str
    tone: str
    grade_codes: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"code": self.code, "label": self.label, "tone": self.tone, "grade_codes": list(self.grade_codes)}


KNEE_SEVERITY_GROUPS: list[SeverityGroup] = [
    SeverityGroup("no_oa", "No definite osteoarthritis (KL 0-1)", TONE_NORMAL, ("kl0", "kl1")),
    SeverityGroup("mild_oa", "Mild osteoarthritis (KL 2)", TONE_MILD, ("kl2",)),
    SeverityGroup("moderate_oa", "Moderate osteoarthritis (KL 3)", TONE_MODERATE, ("kl3",)),
    SeverityGroup("severe_oa", "Severe osteoarthritis (KL 4)", TONE_SEVERE, ("kl4",)),
]


def knee_group_for(grade_code: str) -> SeverityGroup:
    for group in KNEE_SEVERITY_GROUPS:
        if grade_code in group.grade_codes:
            return group
    raise ValueError(f"Unknown knee grade: {grade_code!r}")


def band_probabilities_from_angle(angle_deg: float, sigma_deg: float) -> list[float]:
    """Probability of each Cobb band given a regressed angle with Gaussian error `sigma_deg`.

    `sigma_deg` is the network's RMSE on the validation split, so the reported confidence
    reflects how often an angle this close to a band threshold lands in the right band.
    """
    from math import erf, sqrt

    def cdf(x: float) -> float:
        return 0.5 * (1.0 + erf((x - angle_deg) / (max(sigma_deg, 1e-6) * sqrt(2.0))))

    out = []
    for grade in SCOLIOSIS_SCALE.grades:
        lower = cdf(grade.angle_min) if grade.angle_min is not None else 0.0
        upper = cdf(grade.angle_max) if grade.angle_max is not None else 1.0
        out.append(max(0.0, upper - lower))
    total = sum(out) or 1.0
    return [p / total for p in out]


# ---------------------------------------------------------------------------
# Body-region router
# ---------------------------------------------------------------------------
BODY_REGIONS: list[str] = ["spine", "knee"]

SCALES: dict[str, ScaleDefinition] = {
    "spine": SCOLIOSIS_SCALE,
    "knee": KNEE_OA_SCALE,
}

REGION_LABELS: dict[str, str] = {
    "spine": "Spinal radiograph (posterior-anterior)",
    "knee": "Knee radiograph (anterior-posterior)",
}


def scale_for_region(region: str) -> ScaleDefinition:
    try:
        return SCALES[region]
    except KeyError as exc:  # pragma: no cover - guarded by validation upstream
        raise ValueError(f"Unknown body region: {region!r}") from exc


def severity_for_angle(angle_deg: float) -> GradeDefinition:
    """Map a measured Cobb angle onto its severity band."""
    for grade in SCOLIOSIS_SCALE.grades:
        lower = grade.angle_min if grade.angle_min is not None else float("-inf")
        upper = grade.angle_max if grade.angle_max is not None else float("inf")
        if lower <= angle_deg < upper:
            return grade
    return SCOLIOSIS_SCALE.grades[-1]


def all_scales() -> list[dict]:
    return [SCOLIOSIS_SCALE.to_dict(), KNEE_OA_SCALE.to_dict()]
