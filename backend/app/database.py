"""PostgreSQL persistence layer (SQLAlchemy 2.x + psycopg 3)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import settings


def _normalise_url(url: str) -> str:
    """Accept `postgresql://` / `postgres://` and force the psycopg 3 driver."""
    parsed = make_url(url)
    if not parsed.drivername.startswith(("postgresql", "postgres")):
        raise RuntimeError(
            "OrthoScan AI stores scans in PostgreSQL only. Set SOA_DATABASE_URL to a "
            "postgresql+psycopg:// URL (got driver "
            f"{parsed.drivername!r})."
        )
    if parsed.drivername in {"postgres", "postgresql"}:
        parsed = parsed.set(drivername="postgresql+psycopg")
    return parsed.render_as_string(hide_password=False)


engine = create_engine(
    _normalise_url(settings.database_url),
    echo=False,
    future=True,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_pre_ping=True,  # survive a PostgreSQL restart without a failed request
    # Neon (and PgBouncer generally) pools in transaction mode, where server-side prepared
    # statements break; psycopg would start preparing after 5 repeats of a query.
    connect_args={"prepare_threshold": None, "connect_timeout": 15},
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)


class Base(DeclarativeBase):
    pass


def init_db() -> dict:
    """Create / update the schema (see `migrations.py`). Idempotent."""
    from .migrations import migrate

    return migrate()


def ping() -> bool:
    """True when PostgreSQL answers `SELECT 1` (used by the readiness probe)."""
    from sqlalchemy import text

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


def get_session() -> Iterator[Session]:
    """FastAPI dependency."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
