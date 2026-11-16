"""Create the OrthoScan role and database in a local/remote PostgreSQL server.

Idempotent: safe to run repeatedly. It connects as an administrative user
(default `postgres`), creates the application role and database named in
`SOA_DATABASE_URL` if they do not exist, then creates the tables.

    python scripts/setup_postgres.py                 # prompts for the admin password
    PGPASSWORD=... python scripts/setup_postgres.py  # non-interactive
    python scripts/setup_postgres.py --admin-user postgres --admin-host localhost --admin-port 5432
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psycopg  # noqa: E402
from psycopg import sql  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402

from app.config import settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--admin-user", default="postgres")
    parser.add_argument("--admin-host", default=None, help="default: host from SOA_DATABASE_URL")
    parser.add_argument("--admin-port", type=int, default=None)
    args = parser.parse_args()

    target = make_url(settings.database_url)
    host = args.admin_host or target.host or "localhost"
    port = args.admin_port or target.port or 5432
    password = os.environ.get("PGPASSWORD") or getpass.getpass(
        f"Password for PostgreSQL admin user {args.admin_user!r}: "
    )

    app_user, app_password, app_db = target.username, target.password, target.database
    if not (app_user and app_password and app_db):
        print("SOA_DATABASE_URL must include user, password and database name.", file=sys.stderr)
        return 2

    with psycopg.connect(
        host=host, port=port, user=args.admin_user, password=password, dbname="postgres", autocommit=True
    ) as admin:
        exists = admin.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (app_user,)).fetchone()
        if exists:
            admin.execute(
                sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD {}").format(
                    sql.Identifier(app_user), sql.Literal(app_password)
                )
            )
            print(f"role {app_user!r}: password refreshed")
        else:
            admin.execute(
                sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD {}").format(
                    sql.Identifier(app_user), sql.Literal(app_password)
                )
            )
            print(f"role {app_user!r}: created")

        if admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (app_db,)).fetchone():
            print(f"database {app_db!r}: already exists")
        else:
            admin.execute(
                sql.SQL("CREATE DATABASE {} OWNER {} ENCODING 'UTF8'").format(
                    sql.Identifier(app_db), sql.Identifier(app_user)
                )
            )
            print(f"database {app_db!r}: created")

    from app.database import init_db, ping

    init_db()
    print("tables: ensured" if ping() else "tables: FAILED (cannot reach database as the app role)")
    return 0 if ping() else 1


if __name__ == "__main__":
    raise SystemExit(main())
