"""FastAPI application entrypoint.

Run in development:
    uvicorn app.main:app --reload --port 8000   (from the `backend/` directory)
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from .api import routes_analyze, routes_health, routes_meta, routes_scans
from .config import settings
from .database import init_db
from .ml.registry import registry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("orthoscan")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the database schema and warm every network before serving.

    Doing this here — rather than lazily on the first request — is what keeps
    the first clinician upload as fast as the hundredth.
    """
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    result = init_db()
    logger.info(
        "Database schema at version %s (applied now: %s)",
        result["current"], ", ".join(result["applied"]) or "nothing, already current",
    )
    registry.load()
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title=f"{settings.app_name} API",
    version=settings.app_version,
    description=(
        "Automatic X-ray-based early detection and classification of Scoliosis "
        "and Knee Osteoarthritis. Computer-aided screening only — not a diagnosis."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Process-Time-Ms"],
)
# Reports carry base64 image payloads; gzip cuts the wire size substantially.
app.add_middleware(GZipMiddleware, minimum_size=1024)


@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):  # pragma: no cover
    logger.exception("Unhandled error", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


for module in (routes_health, routes_meta, routes_analyze, routes_scans):
    app.include_router(module.router, prefix=settings.api_prefix)


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "api": settings.api_prefix,
    }
