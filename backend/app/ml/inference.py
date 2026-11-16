"""End-to-end scan orchestration.

One call to `analyse()` performs the complete pipeline described in the project
synopsis: preprocessing -> body-region routing -> severity classification ->
Cobb angle estimation (spine) -> Grad-CAM explanation -> clinical report.

Every stage is individually timed and the timings ship with the response, so
the UI can show exactly where the milliseconds went instead of an
indeterminate spinner.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F

from ..config import settings
from ..utils.images import save_image, to_data_uri
from . import cobb as cobb_module
from .gradcam import GradCAM, focus_regions, overlay_heatmap
from .grading import (
    BODY_REGIONS,
    KNEE_OA_THRESHOLD_INDEX,
    KNEE_SEVERITY_GROUPS,
    REGION_LABELS,
    band_probabilities_from_angle,
    knee_group_for,
    scale_for_region,
    severity_for_angle,
)
import logging

import cv2

from . import crop_suggestions, plain_language, rejection
from .image_checks import count_panels, readability_issue
from .preprocess import decode_image, preprocess, preprocess_gray, quality_report
from .registry import registry
from .scope_gate import GateDecision, UnsupportedImageError
from .spine_column import ColumnTrace, predict_probability, trace_from_probability


@dataclass
class StageTimer:
    """Accumulates per-stage wall time for the response payload."""

    stages: dict[str, float] = field(default_factory=dict)
    _started: float = field(default_factory=time.perf_counter)

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self.stages[name] = round((now - self._started) * 1000, 2)
        self._started = now

    def add(self, name: str) -> None:
        """Like `mark`, but accumulates into a stage that already exists."""
        now = time.perf_counter()
        self.stages[name] = round(self.stages.get(name, 0.0) + (now - self._started) * 1000, 2)
        self._started = now

    def total(self) -> float:
        return round(sum(self.stages.values()), 2)


DETECTION_LABELS = {
    "normal": "Normal spine",
    "scoliosis": "Scoliosis",
    "spondylolisthesis": "Spondylolisthesis",
}


DETECTION_TONES = {"normal": "normal", "scoliosis": "moderate", "spondylolisthesis": "severe"}


def _softmax_probabilities(logits: torch.Tensor) -> np.ndarray:
    return F.softmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.float32)


def _entropy_margin(probs: np.ndarray) -> tuple[float, float]:
    """Return (normalised entropy, top-2 margin) as uncertainty indicators.

    High entropy or a thin margin between the top two grades means the image
    sits on a decision boundary — exactly the case a clinician should re-read.
    """
    clipped = np.clip(probs, 1e-9, 1.0)
    entropy = float(-(clipped * np.log(clipped)).sum())
    max_entropy = float(np.log(len(probs))) or 1.0
    ordered = np.sort(probs)[::-1]
    margin = float(ordered[0] - ordered[1]) if len(ordered) > 1 else 1.0
    return round(entropy / max_entropy, 4), round(margin, 4)


def _member_probabilities(model, tensor: torch.Tensor, tta_hflip: bool) -> np.ndarray:
    probs = _softmax_probabilities(model(tensor)["logits"])
    if tta_hflip:  # mirrored test-time averaging, as used when the network was selected
        probs = (probs + _softmax_probabilities(model(torch.flip(tensor, dims=[3]))["logits"])) / 2
    return probs


def _primary_flip_probabilities(region: str, tensor: torch.Tensor) -> np.ndarray | None:
    """Mirrored pass of the primary network, if it was trained with flip averaging.

    Must run BEFORE the Grad-CAM hooks are attached: a second forward pass through the
    hooked network would overwrite the activations the explanation is computed from.
    """
    if not registry.info[region].tta_hflip:
        return None
    with torch.inference_mode():
        return _softmax_probabilities(registry.branch(region)(torch.flip(tensor, dims=[3]))["logits"])


def _ensemble_probabilities(
    region: str,
    tensor: torch.Tensor,
    primary: np.ndarray,
    prepared_at,
    flipped_primary: np.ndarray | None = None,
) -> tuple[np.ndarray, dict | None]:
    """Soft-vote the primary network with its ensemble members (mean of class probabilities).

    Members may have been trained at a different input size; `prepared_at(size)` returns the
    radiograph letterboxed for that size.
    """
    info_primary = registry.info[region]
    if flipped_primary is not None:
        primary = ((primary + flipped_primary) / 2).astype(np.float32)

    members = registry.ensembles.get(region)
    if not members:
        return primary, None
    stacked = [primary]
    with registry.lock(f"{region}_ensemble"), torch.inference_mode():
        for member in members:
            member_tensor = (
                tensor
                if member["image_size"] == info_primary.image_size
                else registry.to_tensor(prepared_at(member["image_size"]).tensor_input)
            )
            stacked.append(_member_probabilities(member["model"], member_tensor, member["tta_hflip"]))
    votes = np.stack(stacked)
    mean = votes.mean(axis=0).astype(np.float32)
    winner = int(np.argmax(mean))
    info = registry.ensemble_info[region]
    return mean, {
        "name": info["name"],
        "size": info["size"],
        "description": info["description"],
        "metrics": info["metrics"],
        # How many of the networks individually chose the reported grade.
        "agreement": round(float((votes.argmax(axis=1) == winner).mean()), 3),
        "single_model_grade_index": int(np.argmax(primary)),
        "single_model_confidence": round(float(primary.max()), 4),
    }


def route_region(
    tensor: torch.Tensor,
) -> tuple[str, float, dict[str, float], torch.Tensor | None]:
    """Decide whether the radiograph shows a spine or a knee.

    Also returns the router's pooled embedding, which the scope gate reuses so
    that gating costs no second pass through the router trunk.
    """
    router = registry.router
    if router is None:  # pragma: no cover - registry always loads a router
        return BODY_REGIONS[0], 0.0, {}, None

    with registry.lock("router"), torch.inference_mode():
        pooled = router.pool(router.features(tensor))
        probs = _softmax_probabilities(router.classifier(pooled))
        pooled = pooled.flatten(1)

    distribution = {region: round(float(p), 4) for region, p in zip(BODY_REGIONS, probs)}
    index = int(np.argmax(probs))
    return BODY_REGIONS[index], float(probs[index]), distribution, pooled


logger = logging.getLogger(__name__)


def _find_parts(gray: np.ndarray, *, search_knees: bool) -> list:
    """Regions of the picture that could be analysed on their own (never raises)."""
    try:
        return crop_suggestions.suggest(
            gray, score_crops, search_knees=search_knees, tolerance=settings.scope_gate_tolerance
        )
    except Exception:  # noqa: BLE001 - suggestions are a convenience, not a requirement
        logger.exception("Crop suggestion search failed.")
        return []


def score_crops(crops: list[np.ndarray], batch_size: int = 48) -> list[tuple[float, str]]:
    """Scope-gate score and nearest region for each crop (grey arrays) - used to find sub-images."""
    gate, router = registry.scope_gate, registry.router
    if gate is None or router is None or not crops:
        return []
    size = registry.size_for("router")
    out: list[tuple[float, str]] = []
    for start in range(0, len(crops), batch_size):
        batch = torch.stack(
            [torch.from_numpy(preprocess_gray(crop, size).tensor_input) for crop in crops[start : start + batch_size]]
        ).to(registry.device)
        with registry.lock("router"), torch.inference_mode():
            pooled = router.pool(router.features(batch)).flatten(1)
        with registry.lock("scope_gate"):
            out.extend(gate.score_batch(pooled, batch))
    return out


def check_scope(
    raw: bytes,
    tensor: torch.Tensor,
    pooled: torch.Tensor | None,
    forced_region: str | None,
    routed_region: str,
) -> GateDecision | None:
    """Refuse anything that is not a spine or knee radiograph. Returns None if no gate is installed."""
    gate = registry.scope_gate
    if gate is None or pooled is None:
        return None
    with registry.lock("scope_gate"):
        decision = gate.check(
            router_pooled=pooled, tensor=tensor, raw=raw, tolerance=settings.scope_gate_tolerance
        )
    if not decision.accepted:
        description = None
        if registry.describer is not None:
            with registry.lock("describer"):
                description = registry.describer.describe(raw)
        raise rejection.out_of_scope(decision, description)
    if forced_region in BODY_REGIONS and decision.nearest_region != forced_region:
        raise UnsupportedImageError(
            "region_mismatch",
            decision,
            f"This image looks like a {decision.nearest_region} radiograph, but the region was set "
            f"to {forced_region}. Switch the region selector to Auto-detect or "
            f"{decision.nearest_region.capitalize()} and analyse again.",
        )
    # Second opinion. The gate measures "similar to the training radiographs"; the describer was
    # fitted on real-world pictures of many kinds and can recognise, say, a chest film that happens
    # to sit close to the spine cluster. It only vetoes when it is confident.
    if registry.describer is not None:
        with registry.lock("describer"):
            description = registry.describer.describe(raw)
        if description is not None and description.confidence >= settings.describer_veto_confidence:
            intended = forced_region if forced_region in BODY_REGIONS else routed_region
            expected = {"spine": "spine_frontal", "knee": "knee"}[intended]
            if description.kind != "in_scope":
                raise rejection.out_of_scope(decision, description)
            if description.label != expected:
                reason = "region_mismatch" if forced_region in BODY_REGIONS else "region_uncertain"
                raise UnsupportedImageError(reason, decision, description=description)

    if forced_region not in BODY_REGIONS and decision.nearest_region != routed_region:
        # The router and the nearest training radiographs disagree about the body
        # part. Grading with either branch would be a guess, so ask the clinician.
        raise UnsupportedImageError("region_uncertain", decision)
    return decision


# Below this the located column is not trusted enough to draw or to cross-check with.
COLUMN_MIN_CONFIDENCE = 0.55
# Centreline-tangent and regression angles further apart than this are flagged.
COLUMN_DISAGREEMENT_DEG = 15.0


def _locate_column(prepared) -> ColumnTrace | None:
    """Find the vertebral column with the learned localiser; None when it is not installed."""
    model = registry.column_model
    if model is None:
        return None
    with registry.lock("spine_column"):
        prob = predict_probability(model, registry.to_tensor(prepared.tensor_input))
    trace = trace_from_probability(prob)
    if trace.found and trace.confidence < COLUMN_MIN_CONFIDENCE:
        trace.found = False
    return trace


def _screen_spine(prepared) -> dict:
    """Classify the spine as normal / scoliosis / spondylolisthesis.

    Trained on real radiographs (dataset S1, 338 images from one hospital), so
    it complements the Cobb bands, which are learned from synthetic films.
    """
    info = registry.info["spine_detect"]
    model = registry.branch("spine_detect")
    with registry.lock("spine_detect"), torch.inference_mode():
        probs = _softmax_probabilities(model(registry.to_tensor(prepared.tensor_input))["logits"])
    index = int(np.argmax(probs))
    entropy, margin = _entropy_margin(probs)
    return {
        "predicted_code": info.class_codes[index],
        "predicted_label": DETECTION_LABELS.get(info.class_codes[index], info.class_codes[index]),
        "confidence": round(float(probs[index]), 4),
        "entropy": entropy,
        "margin": margin,
        "tone": DETECTION_TONES.get(info.class_codes[index], "mild"),
        "probabilities": [
            {
                "code": code,
                "label": DETECTION_LABELS.get(code, code),
                "short_label": DETECTION_LABELS.get(code, code),
                "tone": DETECTION_TONES.get(code, "mild"),
                "probability": round(float(p), 4),
            }
            for code, p in zip(info.class_codes, probs)
        ],
        "model": {
            "backbone": info.backbone,
            "calibrated": info.calibrated,
            "checkpoint": info.checkpoint,
            "metrics": info.metrics,
            "dataset": info.dataset.get("name"),
        },
    }


def _detection_notes(detection: dict, cobb_payload: dict | None) -> list[str]:
    notes: list[str] = []
    code = detection["predicted_code"]
    if code == "spondylolisthesis":
        notes.append(
            "Spine screening suggests possible spondylolisthesis (vertebral slip) — "
            "a lateral radiograph and clinical review are advised."
        )
    angle_band = (cobb_payload or {}).get("angle_grade_code")
    if code == "normal" and angle_band in {"moderate", "severe"}:
        notes.append(
            "Real-radiograph screening reads the spine as normal while the Cobb angle falls in "
            f"the {angle_band} band — the two estimators disagree; manual measurement is advised."
        )
    if code == "scoliosis" and angle_band == "normal":
        notes.append(
            "Real-radiograph screening suggests scoliosis while the Cobb angle is below 10° — "
            "the two estimators disagree; manual measurement is advised."
        )
    return notes


def analyse(
    raw: bytes,
    *,
    filename: str,
    forced_region: str | None = None,
    explain: bool = True,
    _auto_crop: dict | None = None,
) -> dict:
    """Run the full diagnostic pipeline and return the report payload."""
    timer = StageTimer()
    scan_id = uuid.uuid4().hex[:16]
    created_at = datetime.now(timezone.utc)

    # -- 0. can this picture be read at all? -------------------------------
    # Cheap structural checks first, so the user gets a precise reason instead
    # of a generic "not supported" (and no network runs on a blank file).
    raw_gray = decode_image(raw)
    issue = readability_issue(raw_gray)
    if issue is not None:
        raise rejection.unreadable(issue.code, issue.message)
    panels = count_panels(raw_gray)
    if panels > 1:
        error = rejection.multiple_images(panels)
        error.suggestions = _find_parts(raw_gray, search_knees=False)
        raise error
    timer.mark("checks")

    # -- 1. preprocessing ---------------------------------------------------
    # Each network was trained at its own input size (router/knee 224 px, spine
    # 320 px), so the radiograph is letterboxed once per distinct size.
    router_size = registry.size_for("router")
    prepared_by_size = {router_size: preprocess(raw, size=router_size)}
    timer.mark("preprocess")

    def prepared_at(size: int):
        if size not in prepared_by_size:
            prepared_by_size[size] = preprocess(raw, size=size)
        return prepared_by_size[size]

    # -- 2. scope gate + body-region routing --------------------------------
    # The router always runs: its embedding feeds the scope gate, which refuses
    # anything that is not a spine or knee radiograph before a grade can exist.
    router_tensor = registry.to_tensor(prepared_by_size[router_size].tensor_input)
    region, router_confidence, router_distribution, pooled = route_region(router_tensor)
    timer.mark("route")
    try:
        scope = check_scope(raw, router_tensor, pooled, forced_region, region)
    except UnsupportedImageError as error:
        # Before giving up: a real knee film usually shows more than the joint (both knees, or
        # half the leg). If the picture plausibly is one, look for the joints inside it.
        description = error.description
        looks_knee = (
            (error.decision is not None and error.decision.nearest_region == "knee")
            or region == "knee"
            or (description is not None and description.label == "knee")
        )
        ruled_out = (
            description is not None
            and description.confident
            and description.kind in {"not_medical", "other_modality"}
        )
        if _auto_crop is None and looks_knee and not ruled_out and forced_region != "spine":
            knees = [part for part in _find_parts(raw_gray, search_knees=True) if part.region == "knee"]
            if len(knees) == 1:
                crop = crop_suggestions.crop_array(raw_gray, knees[0].box)
                ok, encoded = cv2.imencode(".png", crop) if crop is not None else (False, None)
                if ok:
                    return analyse(
                        encoded.tobytes(),
                        filename=filename,
                        forced_region=None,
                        explain=explain,
                        _auto_crop=knees[0].to_dict(),
                    )
            elif len(knees) > 1:
                raise rejection.choose_knee(knees, error.decision, description) from error
        raise
    timer.mark("gate")

    router_source = "model"
    if forced_region in BODY_REGIONS:
        region = forced_region
        router_confidence = 1.0
        router_distribution = {r: (1.0 if r == region else 0.0) for r in BODY_REGIONS}
        router_source = "user"

    prepared = prepared_at(registry.size_for(region))
    quality = quality_report(prepared.display_gray)
    tensor = registry.to_tensor(prepared.tensor_input)
    timer.add("preprocess")

    # -- 2b. spine only: is there a spinal column to measure? ---------------
    # Checked before any grading: an angle read off a picture in which the spine
    # cannot even be located would be a number without meaning.
    column: ColumnTrace | None = None
    if region == "spine":
        column = _locate_column(prepared_at(registry.column_info.get("image_size", prepared.working_size)))
        if column is not None and not column.found and settings.require_spine_column:
            raise rejection.spine_not_visible(scope)
        timer.mark("column")

    router_info = registry.router_info
    router_calibrated = bool(router_info and router_info.calibrated)
    region_uncertain = (
        router_source == "model"
        and router_confidence < settings.router_min_confidence
    )

    # -- 3. severity classification (+ fused Grad-CAM forward) -------------
    scale = scale_for_region(region)
    model = registry.branch(region)
    branch_info = registry.info[region]
    wants_explanation = explain and settings.gradcam_enabled

    cam: np.ndarray | None = None
    branch_lock = registry.lock(region)
    with branch_lock:
        flipped = _primary_flip_probabilities(region, tensor)

    if wants_explanation:
        # One forward pass serves both the prediction and the explanation: the
        # Grad-CAM hooks capture activations during the same evaluation that
        # produces the logits, so the heatmap costs only a backward pass.
        with branch_lock, GradCAM(model, model.gradcam_target_layer) as cam_engine:
            outputs = cam_engine.forward(tensor)
            probs = _softmax_probabilities(outputs["logits"])
            angle_pred = float(outputs["angle"][0].detach().cpu()) if "angle" in outputs else None
            # The ensemble decides the grade; Grad-CAM then explains that grade on the
            # primary network, whose forward pass is the one the hooks captured.
            probs, ensemble = _ensemble_probabilities(region, tensor, probs, prepared_at, flipped)
            predicted_index = int(np.argmax(probs))
            timer.mark("classify")
            cam = cam_engine.explain_captured(
                outputs, predicted_index, output_size=prepared.working_size
            )
            timer.mark("gradcam")
    else:
        with branch_lock, torch.inference_mode():
            outputs = model(tensor)
            probs = _softmax_probabilities(outputs["logits"])
            angle_pred = float(outputs["angle"][0].detach().cpu()) if "angle" in outputs else None
        probs, ensemble = _ensemble_probabilities(region, tensor, probs, prepared_at, flipped)
        predicted_index = int(np.argmax(probs))
        timer.mark("classify")

    confidence = float(probs[predicted_index])
    normalised_entropy, top2_margin = _entropy_margin(probs)

    # The reported grade normally comes from the classifier. The spine branch
    # can override it with the measured Cobb angle — see stage 4.
    grade = scale.grade_at(min(predicted_index, len(scale.grades) - 1))
    reported_confidence = confidence
    prediction_source = "classifier"

    class_probabilities = [
        {
            "code": definition.code,
            "label": definition.label,
            "short_label": definition.short_label,
            "tone": definition.tone,
            "probability": round(float(probability), 4),
        }
        for definition, probability in zip(scale.grades, probs)
    ]

    # -- 4. Cobb angle (spine only) ----------------------------------------
    cobb_payload: dict | None = None
    notes: list[str] = []
    band_distribution: list[dict] | None = None
    if region == "spine":
        geometric = cobb_module.estimate_geometric(prepared.display_gray)
        angle, method, cobb_notes = cobb_module.reconcile(
            angle_pred, geometric, model_is_trained=branch_info.calibrated
        )
        notes.extend(cobb_notes)
        if branch_info.calibrated and "synthetic" in str(branch_info.dataset.get("name", "")).lower():
            notes.append(
                "The Cobb-angle network was trained on synthetic radiographs (Spinal-AI2024); "
                "treat its angle and band as a screening estimate and confirm with a manual "
                "Cobb measurement."
            )
        angle_grade = severity_for_angle(angle)

        if branch_info.calibrated and angle_pred is not None:
            # The band is read off the regressed Cobb angle: on held-out data that is
            # markedly more accurate than the separate classification head (paper
            # Table V: 86.6 % vs 76.7 %), and it keeps the band consistent with the
            # angle shown to the clinician. The class head is kept as a cross-check.
            sigma = float(branch_info.metrics.get("angle_val_rmse", 3.65))
            band_probs = band_probabilities_from_angle(angle, sigma)
            classifier_grade = grade
            grade = angle_grade
            reported_confidence = float(band_probs[angle_grade.index])
            prediction_source = "cobb_angle_model"
            band_distribution = [
                {"code": g.code, "short_label": g.short_label, "probability": round(float(p), 4)}
                for g, p in zip(scale.grades, band_probs)
            ]
            if classifier_grade.code != angle_grade.code:
                notes.append(
                    f"The classification head suggests {classifier_grade.short_label} while the "
                    f"regressed Cobb angle ({angle:.1f}°) falls in the {angle_grade.short_label} "
                    "band; the angle-derived band is reported. A manual Cobb measurement is advised."
                )
        elif geometric.confidence >= 0.4:
            # The classification head is untrained, so its argmax is noise —
            # but the geometric trace is measured from the image itself and is
            # a genuine signal. Report the angle-derived band instead of
            # presenting a random grade, and say exactly why.
            grade = angle_grade
            reported_confidence = geometric.confidence
            prediction_source = "cobb_angle"
            notes.append(
                f"Severity was derived from the measured Cobb angle "
                f"({angle:.1f}°), not from the untrained classifier. The "
                "confidence shown is the quality of the midline trace."
            )

        # Where to draw: the learned column when it is found, else the brightness trace.
        midline, apex, midline_source, column_payload = geometric.midline, geometric.apex, "geometric", None
        if column is not None and column.found:
            midline, apex, midline_source = column.centreline, column.apex, "column"
            column_payload = {
                "confidence": column.confidence,
                "angle_deg": column.angle_deg,
                "left_edge": column.left_edge,
                "right_edge": column.right_edge,
                "extent": list(column.extent) if column.extent else None,
            }
            # The geometric trace is no longer what is drawn or cross-checked: drop its remarks.
            notes[:] = [n for n in notes if n not in cobb_notes]
            if (
                branch_info.calibrated
                and angle_pred is not None
                and column.angle_deg is not None
                and abs(column.angle_deg - angle_pred) > COLUMN_DISAGREEMENT_DEG
            ):
                notes.append(
                    f"The regression network reports {angle_pred:.1f}° while the centreline of the located "
                    f"spinal column suggests about {column.angle_deg:.1f}°. The two disagree — a manual "
                    "Cobb measurement is advised."
                )
        elif column is not None:
            notes.append(
                "The spinal column could not be located clearly in this image (it may be cropped, very "
                "dark, or not a frontal view). The drawn midline is approximate and the angle should be "
                "confirmed manually."
            )

        cobb_payload = {
            "angle_deg": angle,
            "method": method,
            "model_angle_deg": round(angle_pred, 1) if angle_pred is not None else None,
            "geometric_angle_deg": geometric.angle_deg,
            "geometric_confidence": geometric.confidence,
            "angle_grade_code": angle_grade.code,
            "angle_grade_label": angle_grade.label,
            # Probability of each band given the regressed angle and its validation RMSE.
            "band_probabilities": band_distribution,
            "midline": midline,
            "midline_source": midline_source,
            "column": column_payload,
            "apex": apex,
        }

    # -- 4b. real-radiograph spine screening (paper dataset S1) -------------
    detection_payload: dict | None = None
    if region == "spine" and registry.has("spine_detect"):
        detection_payload = _screen_spine(prepared_at(registry.size_for("spine_detect")))
        notes.extend(_detection_notes(detection_payload, cobb_payload))
    timer.mark("measure")

    # -- 4c. knee: clinical severity group and OA decision -------------------
    clinical: dict | None = None
    if region == "knee":
        reference = (ensemble or {}).get("metrics") or branch_info.metrics
        group = knee_group_for(grade.code)
        code_to_prob = {d.code: float(p) for d, p in zip(scale.grades, probs)}
        oa_probability = float(sum(probs[KNEE_OA_THRESHOLD_INDEX:]))
        oa_present = grade.index >= KNEE_OA_THRESHOLD_INDEX
        clinical = {
            "group_code": group.code,
            "group_label": group.label,
            "tone": group.tone,
            "group_probability": round(sum(code_to_prob[c] for c in group.grade_codes), 4),
            "groups": [
                {**g.to_dict(), "probability": round(sum(code_to_prob[c] for c in g.grade_codes), 4)}
                for g in KNEE_SEVERITY_GROUPS
            ],
            "oa_present": oa_present,
            "oa_probability": round(oa_probability, 4),
            # Held-out accuracy of each output level, measured on the K1 test split.
            "held_out_accuracy": {
                "exact_grade": reference.get("accuracy"),
                "within_one_grade": reference.get("within_one_grade"),
                "severity_group": reference.get("severity_group_accuracy"),
                "oa_detection": reference.get("oa_detection_accuracy"),
            },
        }
    elif region == "spine" and branch_info.calibrated:
        clinical = {
            "held_out_accuracy": {
                "band_from_angle": branch_info.metrics.get("band_from_angle_accuracy_test"),
                "band_from_class_head": branch_info.metrics.get("band_from_class_head_accuracy_test"),
                "angle_mae_deg": branch_info.metrics.get("angle_mae_deg"),
            }
        }

    # -- 5. render the Grad-CAM explanation --------------------------------
    heatmap_uri: str | None = None
    overlay: np.ndarray | None = None
    regions_of_interest: list[dict] = []
    if cam is not None:
        overlay = overlay_heatmap(prepared.display_gray, cam, alpha=settings.gradcam_alpha)
        regions_of_interest = focus_regions(cam)
        heatmap_uri = to_data_uri(overlay)
    timer.mark("render")

    # -- 6. persistence of the rendered images -----------------------------
    processed_uri = to_data_uri(prepared.display_gray)
    stored: dict[str, str] = {}
    if settings.keep_uploaded_images:
        stored["processed"] = save_image(
            prepared.display_gray, settings.uploads_dir / f"{scan_id}.webp"
        ).name
        if overlay is not None:
            stored["heatmap"] = save_image(
                overlay, settings.heatmaps_dir / f"{scan_id}.webp"
            ).name
    timer.mark("persist")

    # -- 7. reliability flags ----------------------------------------------
    low_confidence = reported_confidence < settings.low_confidence_threshold
    if not branch_info.calibrated:
        notes.append(
            "This branch is running on an ImageNet-pretrained trunk with an "
            "untrained classification head. Scores are NOT clinically meaningful "
            "until the branch is trained — see backend/ml/train.py."
        )
    if low_confidence:
        notes.append(
            "Confidence is below the reporting threshold; a radiologist read is advised."
        )
    if _auto_crop is not None:
        notes.append(
            "The picture showed more than the knee joint, so the joint was located automatically and "
            "only that region was analysed. Check in the viewer that the right area was used; if not, "
            "use the Crop tool to select the joint yourself."
        )
    if scope is None:
        notes.append(
            "Input scope gate is not installed: this upload was not checked for being a spine or "
            "knee radiograph. Run scripts/fit_scope_gate.py."
        )
    if region_uncertain:
        notes.append(
            "The body region could not be determined confidently. Re-run with the "
            "region selected manually if the result looks wrong."
        )
    notes.extend(quality["notes"])

    explanation = plain_language.explain(
        region=region,
        grade_code=grade.code,
        cobb=cobb_payload,
        clinical=clinical,
        screening=detection_payload,
    )

    return {
        "scan_id": scan_id,
        "created_at": created_at.isoformat(),
        "filename": filename,
        "region": {
            "code": region,
            "label": REGION_LABELS[region],
            "confidence": round(router_confidence, 4),
            "source": router_source,
            "calibrated": router_calibrated,
            "uncertain": region_uncertain,
            "distribution": router_distribution,
        },
        "scope": scope.to_dict() if scope is not None else None,
        "condition": {
            "key": scale.key,
            "name": scale.condition,
            "scale_name": scale.name,
            "measurement": scale.measurement,
            "reference": scale.reference,
        },
        "prediction": {
            "grade_index": grade.index,
            "grade_code": grade.code,
            "grade_label": grade.label,
            "short_label": grade.short_label,
            "tone": grade.tone,
            "summary": grade.summary,
            "radiographic_findings": grade.radiographic_findings,
            "recommendation": grade.recommendation,
            "confidence": round(reported_confidence, 4),
            "low_confidence": low_confidence,
            "source": prediction_source,
            "classifier_grade_code": scale.grade_at(predicted_index).code,
            "classifier_confidence": round(confidence, 4),
            "entropy": normalised_entropy,
            "margin": top2_margin,
            "probabilities": class_probabilities,
        },
        "plain_language": explanation,
        "cobb": cobb_payload,
        # Display geometry, kept at the top level because `images` is not stored.
        "display": {
            "content_box": dict(zip(("x", "y", "width", "height"), (round(v, 5) for v in prepared.content_box))),
            "working_size": prepared.working_size,
            # Region of the original upload that was analysed, when it was cropped automatically.
            "auto_crop": _auto_crop,
        },
        "clinical": clinical,
        "spine_screening": detection_payload,
        "explainability": {
            "enabled": cam is not None,
            "method": "Grad-CAM",
            "target_layer": type(model.gradcam_target_layer).__name__,
            "regions_of_interest": regions_of_interest,
        },
        "images": {
            "processed": processed_uri,
            "heatmap": heatmap_uri,
            "original_width": prepared.original_size[0],
            "original_height": prepared.original_size[1],
            "working_size": prepared.working_size,
            "stored": stored,
        },
        "quality": quality,
        "model": {
            "backbone": branch_info.backbone,
            "calibrated": branch_info.calibrated,
            "checkpoint": branch_info.checkpoint,
            "trained_at": branch_info.trained_at,
            "metrics": branch_info.metrics,
            "parameters": branch_info.parameters,
            "ensemble": (
                {
                    **{k: v for k, v in ensemble.items() if not k.startswith("single_model_grade")},
                    "single_model_grade_code": scale.grade_at(ensemble["single_model_grade_index"]).code,
                }
                if ensemble
                else None
            ),
            "device": str(registry.device),
        },
        "pipeline": {
            "preprocess_stages": prepared.stages,
            "timings_ms": timer.stages,
            "total_ms": timer.total(),
        },
        "notes": notes,
        "disclaimer": (
            "Computer-aided screening output. Not a diagnosis. All findings must be "
            "confirmed by a qualified radiologist or orthopaedic clinician."
        ),
    }
