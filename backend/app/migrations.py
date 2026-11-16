"""Schema migrations for PostgreSQL (local server or Neon) - no extra dependency.

Every start-up (and `python scripts/migrate.py`) brings the database to the current schema:

* a `schema_migrations` table records which versioned steps have run;
* each pending step runs in its own transaction, under a transaction-scoped advisory lock so two
  server processes starting together cannot race (the lock is released automatically, which also
  makes this safe behind Neon's pooled, transaction-mode connections);
* a final **reconcile** pass compares the ORM models with the live database and adds any table,
  column or index that is missing. It only ever adds - it never drops or alters data.

To change the schema later: edit `models_db.py`, then append a step to `MIGRATIONS` if the change
needs more than "add a column" (a backfill, a rename, a type change). Never edit a step that has
already been released; add a new one.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from sqlalchemy import Connection, inspect, text
from sqlalchemy.schema import CreateIndex

from .database import Base, engine

logger = logging.getLogger(__name__)

LOCK_KEY = 7_265_001_001  # arbitrary, fixed: identifies "OrthoScan schema migration"


def _m0001_create_tables(connection: Connection) -> None:
    """Initial schema: every table the models declare."""
    from . import models_db  # noqa: F401  (registers the mappers)

    Base.metadata.create_all(bind=connection)


def _m0002_scan_indexes(connection: Connection) -> None:
    """History and dashboard queries filter on region/grade/time; make sure those indexes exist."""
    for statement in (
        "CREATE INDEX IF NOT EXISTS ix_scan_records_created_at_desc ON scan_records (created_at DESC)",
        "CREATE INDEX IF NOT EXISTS ix_scan_records_low_confidence ON scan_records (low_confidence) "
        "WHERE low_confidence",
    ):
        connection.execute(text(statement))


# (version, name, step). Append only.
MIGRATIONS: list[tuple[int, str, Callable[[Connection], None]]] = [
    (1, "create tables", _m0001_create_tables),
    (2, "scan history indexes", _m0002_scan_indexes),
]


def _reconcile(connection: Connection) -> list[str]:
    """Add whatever the models declare but the database lacks. Returns what was added."""
    from . import models_db  # noqa: F401

    added: list[str] = []
    inspector = inspect(connection)
    dialect = connection.dialect
    existing_tables = set(inspector.get_table_names())

    for table in Base.metadata.sorted_tables:
        if table.name not in existing_tables:
            table.create(bind=connection, checkfirst=True)
            added.append(f"table {table.name}")
            continue

        present = {column["name"] for column in inspector.get_columns(table.name)}
        for column in table.columns:
            if column.name in present:
                continue
            ddl = column.type.compile(dialect=dialect)
            default = ""
            if not column.nullable:
                arg = getattr(column.default, "arg", None) if column.default is not None else None
                if isinstance(arg, bool):
                    default = f" DEFAULT {'TRUE' if arg else 'FALSE'}"
                elif isinstance(arg, (int, float)):
                    default = f" DEFAULT {arg}"
                elif isinstance(arg, str):
                    default = " DEFAULT '" + arg.replace("'", "''") + "'"
                else:
                    # No scalar default: a NOT NULL column cannot be added to a populated table.
                    logger.warning("Column %s.%s has no scalar default; adding it as nullable.", table.name, column.name)
            connection.execute(
                text(f'ALTER TABLE "{table.name}" ADD COLUMN IF NOT EXISTS "{column.name}" {ddl}{default}')
            )
            added.append(f"column {table.name}.{column.name}")

        known_indexes = {index["name"] for index in inspector.get_indexes(table.name)}
        for index in table.indexes:
            if index.name and index.name not in known_indexes:
                connection.execute(CreateIndex(index, if_not_exists=True))
                added.append(f"index {index.name}")
    return added


def applied_versions(connection: Connection) -> dict[int, str]:
    rows = connection.execute(text("SELECT version, name FROM schema_migrations ORDER BY version"))
    return {int(version): name for version, name in rows}


def migrate() -> dict:
    """Bring the database to the current schema. Safe to call repeatedly and concurrently."""
    ran: list[str] = []
    with engine.begin() as connection:
        connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": LOCK_KEY})
        connection.execute(
            text(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                " version INTEGER PRIMARY KEY,"
                " name TEXT NOT NULL,"
                " applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
            )
        )
        done = applied_versions(connection)
        for version, name, step in MIGRATIONS:
            if version in done:
                continue
            step(connection)
            connection.execute(
                text("INSERT INTO schema_migrations (version, name) VALUES (:v, :n)"),
                {"v": version, "n": name},
            )
            ran.append(f"{version:04d} {name}")
            logger.info("Applied migration %04d: %s", version, name)
        repaired = _reconcile(connection)
        for item in repaired:
            logger.warning("Schema drift repaired: added %s", item)
    return {"applied": ran, "repaired": repaired, "current": MIGRATIONS[-1][0]}


def status() -> dict:
    with engine.connect() as connection:
        exists = inspect(connection).has_table("schema_migrations")
        done = applied_versions(connection) if exists else {}
        tables = sorted(inspect(connection).get_table_names())
    return {
        "applied": done,
        "pending": [f"{v:04d} {n}" for v, n, _ in MIGRATIONS if v not in done],
        "tables": tables,
    }
