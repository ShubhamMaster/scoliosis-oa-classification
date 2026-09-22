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
from .grading import BODY_REGIONS, REGION_LABELS, scale_for_region, severity_for_angle
from .preprocess import preprocess, quality_report
from .registry import registry


@dataclass
class StageTimer:
    """Accumulates per-stage wall time for the response payload."""

    stages: dict[str, float] = field(default_factory=dict)
    _started: float = field(default_factory=time.perf_counter)

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self.stages[name] = round((now - self._started) * 1000, 2)
        self._started = now

    def total(self) -> float:
        return round(sum(self.stages.values()), 2)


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


def route_region(tensor: torch.Tensor) -> tuple[str, float, dict[str, float]]:
    """Decide whether the radiograph shows a spine or a knee."""
    router = registry.router
    if router is None:  # pragma: no cover - registry always loads a router
        return BODY_REGIONS[0], 0.0, {}

    with registry.lock("router"), torch.inference_mode():
        probs = _softmax_probabilities(router(tensor))

    distribution = {region: round(float(p), 4) for region, p in zip(BODY_REGIONS, probs)}
    index = int(np.argmax(probs))
    return BODY_REGIONS[index], float(probs[index]), distribution


def analyse(
    raw: bytes,
    *,
    filename: str,
    forced_region: str | None = None,
    explain: bool = True,
) -> dict:
    """Run the full diagnostic pipeline and return the report payload."""
    timer = StageTimer()
    scan_id = uuid.uuid4().hex[:16]
    created_at = datetime.now(timezone.utc)

    # -- 1. preprocessing ---------------------------------------------------
    prepared = preprocess(raw, size=registry.image_size)
    quality = quality_report(prepared.display_gray)
    timer.mark("preprocess")

    tensor = registry.to_tensor(prepared.tensor_input)

    # -- 2. body-region routing --------------------------------------------
    if forced_region in BODY_REGIONS:
        region = forced_region
        router_confidence = 1.0
        router_distribution = {r: (1.0 if r == region else 0.0) for r in BODY_REGIONS}
        router_source = "user"
    else:
        region, router_confidence, router_distribution = route_region(tensor)
        router_source = "model"
    timer.mark("route")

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

    if wants_explanation:
        # One forward pass serves both the prediction and the explanation: the
        # Grad-CAM hooks capture activations during the same evaluation that
        # produces the logits, so the heatmap costs only a backward pass.
        with branch_lock, GradCAM(model, model.gradcam_target_layer) as cam_engine:
            outputs = cam_engine.forward(tensor)
            probs = _softmax_probabilities(outputs["logits"])
            angle_pred = float(outputs["angle"][0].detach().cpu()) if "angle" in outputs else None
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
    if region == "spine":
        geometric = cobb_module.estimate_geometric(prepared.display_gray)
        angle, method, cobb_notes = cobb_module.reconcile(
            angle_pred, geometric, model_is_trained=branch_info.calibrated
        )
        notes.extend(cobb_notes)
        angle_grade = severity_for_angle(angle)

        if branch_info.calibrated:
            # Both signals are real. Keep the classifier's grade but never hide
            # a disagreement — the angle is the clinically anchored number.
            if angle_grade.code != grade.code:
                notes.append(
                    f"Classifier band ({grade.short_label}) differs from the measured "
                    f"angle band ({angle_grade.short_label}); the Cobb angle is the "
                    "clinically anchored figure."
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

        cobb_payload = {
            "angle_deg": angle,
            "method": method,
            "model_angle_deg": round(angle_pred, 1) if angle_pred is not None else None,
            "geometric_angle_deg": geometric.angle_deg,
            "geometric_confidence": geometric.confidence,
            "angle_grade_code": angle_grade.code,
            "angle_grade_label": angle_grade.label,
            "midline": geometric.midline,
            "apex": geometric.apex,
        }
    timer.mark("measure")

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
    if region_uncertain:
        notes.append(
            "The body region could not be determined confidently. Re-run with the "
            "region selected manually if the result looks wrong."
        )
    notes.extend(quality["notes"])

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
        "cobb": cobb_payload,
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
