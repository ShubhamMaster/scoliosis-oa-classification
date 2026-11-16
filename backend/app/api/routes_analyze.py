"""Scan endpoint — upload an x-ray, get a graded, explained report."""

from __future__ import annotations

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_session
from ..ml.grading import BODY_REGIONS
from ..ml.inference import analyse
from ..ml.scope_gate import UnsupportedImageError
from ..ml.preprocess import ImageDecodeError
from ..models_db import ScanRecord

logger = logging.getLogger(__name__)
router = APIRouter(tags=["analysis"])


def _validate_upload(file: UploadFile, raw: bytes) -> None:
    if not raw:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The uploaded file is empty.")

    if len(raw) > settings.max_upload_bytes:
        limit_mb = settings.max_upload_bytes / (1024 * 1024)
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"File exceeds the {limit_mb:.0f} MB limit.",
        )

    content_type = (file.content_type or "").lower()
    if content_type and content_type not in settings.allowed_mime_list:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported file type {content_type!r}. "
            f"Accepted: {', '.join(settings.allowed_mime_list)}.",
        )


def _persist(session: Session, report: dict) -> None:
    """Write the scan to history. A storage failure must not fail the scan."""
    cobb = report.get("cobb") or {}
    stored = report["images"].get("stored", {})
    try:
        session.add(
            ScanRecord(
                scan_id=report["scan_id"],
                created_at=datetime.fromisoformat(report["created_at"]),
                filename=report["filename"],
                region=report["region"]["code"],
                region_confidence=report["region"]["confidence"],
                condition=report["condition"]["name"],
                grade_code=report["prediction"]["grade_code"],
                grade_label=report["prediction"]["grade_label"],
                tone=report["prediction"]["tone"],
                confidence=report["prediction"]["confidence"],
                low_confidence=report["prediction"]["low_confidence"],
                cobb_angle=cobb.get("angle_deg"),
                quality_score=report["quality"]["score"],
                backbone=report["model"]["backbone"],
                calibrated=report["model"]["calibrated"],
                total_ms=report["pipeline"]["total_ms"],
                processed_image=stored.get("processed"),
                heatmap_image=stored.get("heatmap"),
                notes="\n".join(report["notes"]),
                # Images are stripped: base64 blobs do not belong in the database.
                report_json={k: v for k, v in report.items() if k != "images"},
            )
        )
        session.commit()
    except Exception:  # noqa: BLE001
        session.rollback()
        logger.exception("Failed to persist scan %s", report["scan_id"])


@router.post("/analyze", summary="Analyse a spinal or knee radiograph")
async def analyze_xray(
    file: UploadFile = File(..., description="X-ray image (PNG, JPEG, BMP, TIFF or WebP)"),
    region: str | None = Form(
        None, description="Force the body region: 'spine' or 'knee'. Omit to auto-detect."
    ),
    explain: bool = Form(True, description="Generate the Grad-CAM explanation."),
    save: bool = Form(True, description="Record this scan in the history log."),
    session: Session = Depends(get_session),
) -> dict:
    raw = await file.read()
    _validate_upload(file, raw)

    forced = region.strip().lower() if region else None
    if forced in {"", "auto", "none"}:
        forced = None
    if forced is not None and forced not in BODY_REGIONS:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"Unknown region {forced!r}. Expected one of {BODY_REGIONS} or omit for auto-detection.",
        )

    try:
        # Torch inference is CPU/GPU-bound and blocking — keep the event loop free.
        report = await run_in_threadpool(
            analyse,
            raw,
            filename=file.filename or "upload",
            forced_region=forced,
            explain=explain,
        )
    except ImageDecodeError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except UnsupportedImageError as exc:
        # The input gate refused the image: no grade is produced and nothing is stored.
        logger.info("Rejected %s: %s", file.filename, exc.reason)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, exc.to_detail()) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Analysis failed for %s", file.filename)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, "Analysis failed while processing this image."
        ) from exc

    if save:
        await run_in_threadpool(_persist, session, report)
    report["saved"] = save

    return report
