"""SQLite persistence for triage results.

The full result object is stored as JSON alongside summary columns used by
the history list. The database lives at ``DATABASE_PATH`` (env) or
``data/vibetriage.db`` under the project root. A fresh connection is opened
per call, which keeps the module safe to use from FastAPI's thread pool.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

_SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT NOT NULL,
    machine_id   TEXT NOT NULL,
    machine_type TEXT NOT NULL,
    source       TEXT NOT NULL,
    scenario     TEXT,
    health_score REAL NOT NULL,
    severity     TEXT NOT NULL,
    top_fault    TEXT NOT NULL,
    confidence   REAL NOT NULL,
    result_json  TEXT NOT NULL
)
"""


def _db_path() -> Path:
    env = os.environ.get("DATABASE_PATH")
    return Path(env) if env else _PROJECT_ROOT / "data" / "vibetriage.db"


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute(_SCHEMA)
    return conn


def save_result(result: dict) -> int:
    """Insert a result (without ``id``) and return its new id."""
    diagnosis = result["diagnosis"]
    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO results (
                created_at, machine_id, machine_type, source, scenario,
                health_score, severity, top_fault, confidence, result_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["created_at"],
                result["machine_id"],
                result["machine_type"],
                result["source"],
                result.get("scenario"),
                float(diagnosis["health_score"]),
                diagnosis["severity"],
                diagnosis["top_fault"],
                float(diagnosis["confidence"]),
                json.dumps(result),
            ),
        )
        return int(cursor.lastrowid)


def list_history(limit: int = 100) -> list[dict]:
    """Newest-first summary rows for the history list."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, machine_id, machine_type, source, scenario,
                   health_score, severity, top_fault, confidence
            FROM results ORDER BY id DESC LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [
        {
            "id": int(row["id"]),
            "created_at": row["created_at"],
            "machine_id": row["machine_id"],
            "machine_type": row["machine_type"],
            "source": row["source"],
            "scenario": row["scenario"],
            "health_score": float(row["health_score"]),
            "severity": row["severity"],
            "top_fault": row["top_fault"],
            "confidence": float(row["confidence"]),
        }
        for row in rows
    ]


def get_result(result_id: int) -> dict | None:
    """Full stored result object (including ``id``), or None if missing."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, result_json FROM results WHERE id = ?", (int(result_id),)
        ).fetchone()
    if row is None:
        return None
    result = json.loads(row["result_json"])
    result["id"] = int(row["id"])
    return result


def delete_result(result_id: int) -> bool:
    """Delete a result; returns True if a row was removed."""
    with _connect() as conn:
        cursor = conn.execute("DELETE FROM results WHERE id = ?", (int(result_id),))
        return cursor.rowcount > 0
