"""One read-only connection helper for the bias-audit scripts.

Reads ``DATABASE_URL`` from this repository's ``.env`` and hands back rows as
dicts. Nothing here writes: every query the audit ran is a SELECT.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def dsn() -> str:
    """The deployment's DSN, with the SQLAlchemy driver prefix stripped."""
    url = os.environ.get("DATABASE_URL")
    if not url:
        env = (REPO / ".env").read_text()
        for line in env.splitlines():
            if line.startswith("DATABASE_URL="):
                url = line.split("=", 1)[1].strip()
                break
    if not url:
        raise SystemExit("DATABASE_URL is not set and is not in .env")
    return url.replace("postgresql+psycopg://", "postgresql://")


def query(sql: str, params=None) -> list[dict]:
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(dsn(), row_factory=dict_row, connect_timeout=30) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params or ())
            if cur.description is None:
                return []
            return cur.fetchall()


if __name__ == "__main__":  # ad-hoc: python _db.py "select 1 as n"
    import json

    print(json.dumps(query(sys.argv[1], sys.argv[2:]), default=str, indent=2))
