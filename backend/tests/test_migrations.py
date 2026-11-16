"""Migration runner: idempotent, repairs drift, records versions (runs on the test database)."""

from sqlalchemy import inspect, text


def test_migrate_is_idempotent_and_records_every_step(database_available):
    import pytest

    if not database_available:
        pytest.skip("PostgreSQL not reachable")
    from app.database import engine
    from app.migrations import MIGRATIONS, migrate, status

    migrate()
    again = migrate()
    assert again["applied"] == [] and again["repaired"] == []
    assert status()["pending"] == [] and set(status()["applied"]) == {v for v, _, _ in MIGRATIONS}
    assert "scan_records" in inspect(engine).get_table_names()


def test_missing_column_and_index_are_added_back(database_available):
    import pytest

    if not database_available:
        pytest.skip("PostgreSQL not reachable")
    from app.database import engine
    from app.migrations import migrate

    migrate()
    with engine.begin() as connection:
        connection.execute(text("ALTER TABLE scan_records DROP COLUMN notes"))
        connection.execute(text("DROP INDEX IF EXISTS ix_scan_region_created"))
    repaired = migrate()["repaired"]
    assert "column scan_records.notes" in repaired and "index ix_scan_region_created" in repaired
    assert "notes" in {c["name"] for c in inspect(engine).get_columns("scan_records")}
