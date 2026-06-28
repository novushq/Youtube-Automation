"""Persistent SQLite stock image library + manifest helper."""

from __future__ import annotations
import sqlite3
import json
import os
from datetime import datetime
from pathlib import Path


DB_FILE = Path(__file__).parent.parent / "stock_library.db"
MANIFEST_FILE = Path(__file__).parent.parent / "library_manifest.json"

DDL = """
CREATE TABLE IF NOT EXISTS assets (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path    TEXT    NOT NULL,
    base_prompt   TEXT    NOT NULL,
    scene_context TEXT    NOT NULL,
    channel_niche TEXT    NOT NULL DEFAULT '',
    created_at    TEXT    NOT NULL,
    run_id        TEXT    NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_niche    ON assets(channel_niche);
CREATE INDEX IF NOT EXISTS idx_created  ON assets(created_at);
CREATE VIRTUAL TABLE IF NOT EXISTS assets_fts USING fts5(
    base_prompt, scene_context, content='assets', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS assets_ai AFTER INSERT ON assets BEGIN
    INSERT INTO assets_fts(rowid, base_prompt, scene_context)
    VALUES (new.id, new.base_prompt, new.scene_context);
END;
"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_FILE))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(DDL)


def save_asset(
    image_path: str,
    base_prompt: str,
    scene_context: str,
    channel_niche: str = "",
    run_id: str = "",
) -> int:
    created_at = datetime.utcnow().isoformat()
    with _connect() as conn:
        cur = conn.execute(
            """INSERT INTO assets (image_path, base_prompt, scene_context,
               channel_niche, created_at, run_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (image_path, base_prompt, scene_context, channel_niche, created_at, run_id),
        )
        row_id = cur.lastrowid

    # Mirror to JSON manifest for quick inspection without SQL tooling
    _append_manifest(
        {
            "id": row_id,
            "image_path": image_path,
            "base_prompt": base_prompt,
            "scene_context": scene_context,
            "channel_niche": channel_niche,
            "created_at": created_at,
            "run_id": run_id,
        }
    )
    return row_id


def search_assets(query: str, limit: int = 10) -> list[dict]:
    """Full-text search across prompt + context columns."""
    with _connect() as conn:
        rows = conn.execute(
            """SELECT a.* FROM assets a
               JOIN assets_fts f ON a.id = f.rowid
               WHERE assets_fts MATCH ?
               ORDER BY rank LIMIT ?""",
            (query, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def _append_manifest(record: dict) -> None:
    data: list = []
    if MANIFEST_FILE.exists():
        try:
            data = json.loads(MANIFEST_FILE.read_text())
        except json.JSONDecodeError:
            data = []
    data.append(record)
    MANIFEST_FILE.write_text(json.dumps(data, indent=2))
