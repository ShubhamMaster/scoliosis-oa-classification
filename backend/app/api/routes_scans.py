"""Scan history: list, retrieve, delete and aggregate statistics."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_session
from ..ml.grading import BODY_REGIONS, SCALES
from ..models_db import ScanRecord, as_utc_iso

router = APIRouter(tags=["history"])


@router.get("/scans", summary="List previous scans, newest first")
def list_scans(
    limit: int = Query(25, ge=1, le=200),
    offset: int = Query(0, ge=0),
    region: str | None = Query(None, description="Filter by 'spine' or 'knee'"),
    session: Session = Depends(get_session),
) -> dict:
    if region is not None and region not in BODY_REGIONS:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown region {region!r}.")

    stmt = select(ScanRecord)
    count_stmt = select(func.count()).select_from(ScanRecord)
    if region:
        stmt = stmt.where(ScanRecord.region == region)
        count_stmt = count_stmt.where(ScanRecord.region == region)

    total = session.execute(count_stmt).scalar_one()
    records = (
        session.execute(stmt.order_by(ScanRecord.created_at.desc()).offset(offset).limit(limit))
        .scalars()
        .all()
    )

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [record.summary() for record in records],
    }


@router.get("/scans/stats", summary="Aggregate statistics for the dashboard")
def scan_stats(session: Session = Depends(get_session)) -> dict:
    # All aggregation runs inside PostgreSQL; only five summary rows are loaded.
    total = session.execute(select(func.count()).select_from(ScanRecord)).scalar_one()

    if total == 0:
        return {
            "total": 0,
            "by_region": {region: 0 for region in BODY_REGIONS},
            "by_tone": {},
            "by_grade": {},
            "average_confidence": None,
            "average_latency_ms": None,
            "average_quality": None,
            "low_confidence_count": 0,
            "flagged_count": 0,
            "latest": [],
        }

    def grouped(*columns) -> list[tuple]:
        return session.execute(
            select(*columns, func.count()).group_by(*columns)
        ).all()

    by_region = {region: n for region, n in grouped(ScanRecord.region)}
    by_tone = {tone: n for tone, n in grouped(ScanRecord.tone)}
    by_grade = {f"{region}:{code}": n for region, code, n in grouped(ScanRecord.region, ScanRecord.grade_code)}

    averages = session.execute(
        select(
            func.avg(ScanRecord.confidence),
            func.avg(ScanRecord.total_ms),
            func.avg(ScanRecord.quality_score),
            func.count().filter(ScanRecord.low_confidence.is_(True)),
        )
    ).one()
    latest = (
        session.execute(select(ScanRecord).order_by(ScanRecord.created_at.desc()).limit(5))
        .scalars()
        .all()
    )

    return {
        "total": total,
        "by_region": {region: by_region.get(region, 0) for region in BODY_REGIONS},
        "by_tone": by_tone,
        "by_grade": by_grade,
        "average_confidence": round(float(averages[0]), 4),
        "average_latency_ms": round(float(averages[1]), 1),
        "average_quality": round(float(averages[2]), 1),
        "low_confidence_count": int(averages[3]),
        # "Flagged" = anything a clinician should look at first.
        "flagged_count": sum(n for tone, n in by_tone.items() if tone in {"moderate", "severe"}),
        "latest": [r.summary() for r in latest],
    }


@router.get("/scans/{scan_id}", summary="Retrieve one stored report")
def get_scan(scan_id: str, session: Session = Depends(get_session)) -> dict:
    record = session.execute(
        select(ScanRecord).where(ScanRecord.scan_id == scan_id)
    ).scalar_one_or_none()
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No scan with id {scan_id!r}.")

    report = dict(record.report_json or {})
    report["images"] = {
        "processed_url": f"{settings.api_prefix}/scans/{scan_id}/image/processed"
        if record.processed_image
        else None,
        "heatmap_url": f"{settings.api_prefix}/scans/{scan_id}/image/heatmap"
        if record.heatmap_image
        else None,
    }
    report["summary"] = record.summary()
    return report


@router.get("/scans/{scan_id}/image/{kind}", summary="Serve a stored scan image")
def get_scan_image(scan_id: str, kind: str, session: Session = Depends(get_session)):
    if kind not in {"processed", "heatmap"}:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "kind must be 'processed' or 'heatmap'.")

    record = session.execute(
        select(ScanRecord).where(ScanRecord.scan_id == scan_id)
    ).scalar_one_or_none()
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No scan with id {scan_id!r}.")

    filename = record.processed_image if kind == "processed" else record.heatmap_image
    directory = settings.uploads_dir if kind == "processed" else settings.heatmaps_dir
    if not filename:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No {kind} image stored for this scan.")

    path = directory / filename
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The stored image file is missing.")

    return FileResponse(
        path,
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


# A `-> None` annotation would make FastAPI infer NoneType as the response
# model, which it rejects for 204. Returning `Response` directly is the
# supported way to declare a genuinely empty body.
@router.delete("/scans/{scan_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_scan(scan_id: str, session: Session = Depends(get_session)) -> Response:
    record = session.execute(
        select(ScanRecord).where(ScanRecord.scan_id == scan_id)
    ).scalar_one_or_none()
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No scan with id {scan_id!r}.")

    for filename, directory in (
        (record.processed_image, settings.uploads_dir),
        (record.heatmap_image, settings.heatmaps_dir),
    ):
        if filename:
            (directory / filename).unlink(missing_ok=True)

    session.delete(record)
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/scans/{scan_id}/report", summary="Plain-text clinical report")
def text_report(scan_id: str, session: Session = Depends(get_session)) -> dict:
    record = session.execute(
        select(ScanRecord).where(ScanRecord.scan_id == scan_id)
    ).scalar_one_or_none()
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No scan with id {scan_id!r}.")

    report = record.report_json or {}
    prediction = report.get("prediction", {})
    scale = SCALES.get(record.region)

    lines = [
        f"{settings.app_name} — Computer-Aided Screening Report",
        "=" * 58,
        f"Scan ID        : {record.scan_id}",
        f"Captured       : {as_utc_iso(record.created_at) or '-'}",
        f"Source file    : {record.filename}",
        f"Body region    : {record.region}",
        f"Condition      : {record.condition}",
        f"Grading scale  : {scale.name if scale else '-'}",
        "",
        f"FINDING        : {record.grade_label}",
        f"Confidence     : {record.confidence * 100:.1f}%",
    ]
    if record.cobb_angle is not None:
        lines.append(f"Cobb angle     : {record.cobb_angle:.1f} degrees")
    clinical = report.get("clinical") or {}
    if clinical.get("group_label"):
        lines.append(f"Severity group : {clinical['group_label']}")
        lines.append(
            "Osteoarthritis : "
            + ("present" if clinical.get("oa_present") else "no definite OA")
            + f" (OA probability {clinical.get('oa_probability', 0) * 100:.0f}%)"
        )
    held_out = {k: v for k, v in (clinical.get("held_out_accuracy") or {}).items() if v is not None}
    if held_out:
        lines.append(
            "Held-out accuracy: "
            + ", ".join(
                f"{name.replace('_', ' ')} {value:.2f} deg" if name.endswith("_deg")
                else f"{name.replace('_', ' ')} {value * 100:.1f}%"
                for name, value in held_out.items()
            )
        )
    lines += [
        f"Image quality  : {record.quality_score:.1f}/100",
        f"Model          : {record.backbone} ({'calibrated' if record.calibrated else 'UNCALIBRATED'})",
        "",
        "Radiographic findings:",
        f"  {prediction.get('radiographic_findings', '-')}",
        "",
        "Recommendation:",
        f"  {prediction.get('recommendation', '-')}",
    ]
    if record.notes:
        lines += ["", "Notes:"] + [f"  - {n}" for n in record.notes.split("\n") if n]
    lines += ["", report.get("disclaimer", "")]

    return {"scan_id": record.scan_id, "text": "\n".join(lines)}
