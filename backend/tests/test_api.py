"""End-to-end API tests against PostgreSQL (skipped when the database is unreachable)."""

import io

import pytest


@pytest.fixture()
def no_gate(client, monkeypatch):
    """The drawn test image is out of scope by design; test_scope_gate.py covers the gate itself."""
    from app.ml.registry import registry

    monkeypatch.setattr(registry, "scope_gate", None)
    monkeypatch.setattr(registry, "column_model", None)   # the drawn image has no real spine


def test_ready_reports_postgresql(client):
    body = client.get("/api/ready").json()
    assert body["database"] == "postgresql"
    assert body["ready"] is True


def test_analyze_persists_to_postgres_and_round_trips(client, no_gate, png_bytes):
    response = client.post(
        "/api/analyze",
        files={"file": ("pytest.png", io.BytesIO(png_bytes), "image/png")},
        data={"region": "knee", "explain": "false", "save": "true"},
    )
    assert response.status_code == 200, response.text
    scan_id = response.json()["scan_id"]

    stored = client.get(f"/api/scans/{scan_id}")
    assert stored.status_code == 200
    assert stored.json()["summary"]["scan_id"] == scan_id

    assert client.get("/api/scans/stats").json()["total"] >= 1
    assert scan_id in client.get(f"/api/scans/{scan_id}/report").json()["text"]

    assert client.delete(f"/api/scans/{scan_id}").status_code == 204
    assert client.get(f"/api/scans/{scan_id}").status_code == 404


def test_rejects_unknown_region_and_empty_file(client, png_bytes):
    bad_region = client.post(
        "/api/analyze",
        files={"file": ("x.png", io.BytesIO(png_bytes), "image/png")},
        data={"region": "hip"},
    )
    assert bad_region.status_code == 400
    empty = client.post("/api/analyze", files={"file": ("x.png", io.BytesIO(b""), "image/png")})
    assert empty.status_code == 400
