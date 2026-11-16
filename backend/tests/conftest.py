"""Shared fixtures. API tests need the PostgreSQL database from SOA_DATABASE_URL."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Tests run against SOA_TEST_DATABASE_URL (from .env or the environment) so they never write to the
# real database that SOA_DATABASE_URL may point at.
import os  # noqa: E402

from dotenv import dotenv_values  # noqa: E402

_test_url = os.environ.get("SOA_TEST_DATABASE_URL") or dotenv_values(Path(__file__).resolve().parent.parent / ".env").get("SOA_TEST_DATABASE_URL")
if _test_url:
    os.environ["SOA_DATABASE_URL"] = _test_url


def synthetic_radiograph(size: int = 480, *, curve: float = 0.0) -> bytes:
    """A crude vertical 'spine' on a dark field, optionally bent — enough to exercise the pipeline."""
    import cv2

    img = np.full((size, size), 25, np.uint8)
    xs = (size / 2 + curve * np.sin(np.linspace(0, np.pi, size))).astype(int)
    for y in range(0, size, 3):
        cv2.circle(img, (int(xs[y]), y), 14, 190, -1)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="session")
def database_available() -> bool:
    from app.database import ping

    return ping()


@pytest.fixture(scope="session")
def client(database_available):
    if not database_available:
        pytest.skip("PostgreSQL not reachable — run `python scripts/setup_postgres.py` first")
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def png_bytes() -> bytes:
    return synthetic_radiograph()
