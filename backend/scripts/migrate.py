"""Create or update the database schema. Runs automatically at server start; use this to do it
ahead of time (CI, first deploy) or to inspect state.

    python scripts/migrate.py            # apply everything pending, repair drift
    python scripts/migrate.py --status   # show applied/pending steps and tables, change nothing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy.engine import make_url  # noqa: E402

from app.config import settings  # noqa: E402
from app.migrations import migrate, status  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    url = make_url(settings.database_url)
    print(f"database: {url.host}:{url.port or 5432}/{url.database} as {url.username}")
    try:
        print(json.dumps(status() if args.status else migrate(), indent=2, default=str))
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {type(exc).__name__}: {str(exc).splitlines()[0]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
