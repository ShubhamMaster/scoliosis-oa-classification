"""Metadata endpoints.

The frontend bootstraps entirely from here: grading scales, thresholds, model
status and upload limits are fetched once at startup, so no clinical constant
is ever duplicated in TypeScript.
"""

from __future__ import annotations

from fastapi import APIRouter

from ..config import settings
from ..ml.grading import BODY_REGIONS, REGION_LABELS, all_scales
from ..ml.registry import registry

router = APIRouter(tags=["meta"])


@router.get("/meta/scales", summary="Clinical grading scales")
def get_scales() -> dict:
    return {
        "regions": [
            {"code": code, "label": REGION_LABELS[code]} for code in BODY_REGIONS
        ],
        "scales": all_scales(),
    }


@router.get("/meta/models", summary="Loaded model status")
def get_models() -> dict:
    return registry.status()


@router.get("/meta/config", summary="Client-facing configuration")
def get_config() -> dict:
    return {
        "app_name": settings.app_name,
        "app_version": settings.app_version,
        "max_upload_bytes": settings.max_upload_bytes,
        "accepted_mime_types": settings.allowed_mime_list,
        "image_size": settings.image_size,
        "low_confidence_threshold": settings.low_confidence_threshold,
        "router_min_confidence": settings.router_min_confidence,
        "gradcam_enabled": settings.gradcam_enabled,
        "history_enabled": True,
    }
