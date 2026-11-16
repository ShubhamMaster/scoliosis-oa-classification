"""Liveness and readiness probes."""

from __future__ import annotations

import time

from fastapi import APIRouter

from ..config import settings
from ..database import ping
from ..ml.registry import registry

router = APIRouter(tags=["health"])

_STARTED_AT = time.time()


@router.get("/health", summary="Liveness probe")
def health() -> dict:
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "uptime_seconds": round(time.time() - _STARTED_AT, 1),
    }


@router.get("/ready", summary="Readiness probe — true only once models are warm")
def ready() -> dict:
    database_ok = ping()
    return {
        "ready": registry.loaded and database_ok,
        "database": "postgresql" if database_ok else "unreachable",
        "device": str(registry.device),
        "load_seconds": registry.load_seconds,
        "calibrated_branches": [k for k, v in registry.info.items() if v.calibrated],
    }
