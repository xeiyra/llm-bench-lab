"""Thin SQLite repository: WAL connections + ``PRAGMA user_version`` migrations.

Migrations are checked-in SQL steps (``migrations/NNN_*.sql``), applied in
order by :func:`bootstrap`; no alembic (M0 decision).
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"

_MIGRATION_NAME = re.compile(r"^(\d{3})_.*\.sql$")


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a WAL-mode connection with foreign keys on."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    return conn


def get_user_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def _migration_steps() -> list[tuple[int, Path]]:
    steps: list[tuple[int, Path]] = []
    for path in sorted(MIGRATIONS_DIR.iterdir()):
        match = _MIGRATION_NAME.match(path.name)
        if match:
            steps.append((int(match.group(1)), path))
    return sorted(steps)


def bootstrap(conn: sqlite3.Connection) -> int:
    """Apply every migration step newer than ``user_version``; return the version."""
    version = get_user_version(conn)
    for step, path in _migration_steps():
        if step <= version:
            continue
        conn.executescript(path.read_text(encoding="utf-8"))
        conn.execute(f"PRAGMA user_version = {step}")
        conn.commit()
        version = step
    return version
