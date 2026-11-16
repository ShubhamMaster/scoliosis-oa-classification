"""ORM models — one row per completed scan."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def as_utc_iso(value: datetime | None) -> str | None:
    """Serialise a timestamp with an explicit UTC offset.

    PostgreSQL returns aware datetimes for `timestamptz`, but a naive value
    (e.g. from a hand-written row) would be read by the browser as local time,
    so a missing offset is normalised to UTC here.
    """
    if value is None:
        return None
    aware = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value
    return aware.isoformat()


class ScanRecord(Base):
    """A persisted diagnostic run.

    The full report is kept in `report_json` so the history view can re-render
    a past scan exactly as it was, while the flattened columns above it make
    filtering and aggregate statistics cheap.
    """

    __tablename__ = "scan_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scan_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True
    )

    filename: Mapped[str] = mapped_column(String(255))
    region: Mapped[str] = mapped_column(String(16), index=True)
    region_confidence: Mapped[float] = mapped_column(Float, default=0.0)

    condition: Mapped[str] = mapped_column(String(64))
    grade_code: Mapped[str] = mapped_column(String(32), index=True)
    grade_label: Mapped[str] = mapped_column(String(64))
    tone: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    low_confidence: Mapped[bool] = mapped_column(Boolean, default=False)

    cobb_angle: Mapped[float | None] = mapped_column(Float, nullable=True)
    quality_score: Mapped[float] = mapped_column(Float, default=0.0)

    backbone: Mapped[str] = mapped_column(String(32), default="")
    calibrated: Mapped[bool] = mapped_column(Boolean, default=False)
    total_ms: Mapped[float] = mapped_column(Float, default=0.0)

    processed_image: Mapped[str | None] = mapped_column(String(64), nullable=True)
    heatmap_image: Mapped[str | None] = mapped_column(String(64), nullable=True)

    notes: Mapped[str] = mapped_column(Text, default="")
    report_json: Mapped[dict] = mapped_column(JSONB, default=dict)

    __table_args__ = (Index("ix_scan_region_created", "region", "created_at"),)

    def summary(self) -> dict:
        """Compact shape used by the history list — no base64 payloads."""
        return {
            "scan_id": self.scan_id,
            "created_at": as_utc_iso(self.created_at),
            "filename": self.filename,
            "region": self.region,
            "condition": self.condition,
            "grade_code": self.grade_code,
            "grade_label": self.grade_label,
            "tone": self.tone,
            "confidence": round(self.confidence, 4),
            "low_confidence": self.low_confidence,
            "cobb_angle": self.cobb_angle,
            "quality_score": self.quality_score,
            "backbone": self.backbone,
            "calibrated": self.calibrated,
            "total_ms": self.total_ms,
            "processed_image": self.processed_image,
            "heatmap_image": self.heatmap_image,
        }
