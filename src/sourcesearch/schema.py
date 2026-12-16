"""Plain SQLite schema and read-only open helper for the prebuilt search database.

The workspace reads this database with only the standard library ``sqlite3`` module
and NumPy. There is no sqlite-vec dependency: vectors are stored as raw float32
little-endian BLOBs in the ``vectors`` table and compared with NumPy cosine similarity.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = "1"

REQUIRED_TABLES = frozenset({"meta", "documents", "chunks", "chunks_fts", "vectors"})

PLAIN_SCHEMA_SQL = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE documents (
    id INTEGER PRIMARY KEY,
    doc_id TEXT UNIQUE NOT NULL,
    source_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    title TEXT NOT NULL,
    author TEXT NOT NULL,
    language TEXT NOT NULL,
    category TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    indexed_at TEXT NOT NULL
);
CREATE INDEX idx_documents_source_path ON documents(source_path);

CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    section TEXT NOT NULL,
    text TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    word_count INTEGER NOT NULL
);
CREATE INDEX idx_chunks_document_id ON chunks(document_id);

CREATE VIRTUAL TABLE chunks_fts USING fts5(text, section, title, tokenize='porter unicode61');

CREATE TABLE vectors (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    embedding BLOB NOT NULL
);
"""


def open_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open the plain database read-only with defensive settings, then verify schema."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {path}")
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        for flag_id, enabled in (
            (getattr(sqlite3, "SQLITE_DBCONFIG_DEFENSIVE", None), True),
            (getattr(sqlite3, "SQLITE_DBCONFIG_TRUSTED_SCHEMA", None), False),
            (getattr(sqlite3, "SQLITE_DBCONFIG_ENABLE_TRIGGER", None), False),
            (getattr(sqlite3, "SQLITE_DBCONFIG_ENABLE_VIEW", None), False),
        ):
            if flag_id is not None:
                conn.setconfig(flag_id, enabled)
        _verify_schema(conn)
    except Exception:
        conn.close()
        raise
    return conn


def _verify_schema(conn: sqlite3.Connection) -> None:
    bad = conn.execute(
        "SELECT type, name FROM sqlite_master WHERE type IN ('view','trigger') LIMIT 1"
    ).fetchone()
    if bad is not None:
        raise ValueError(f"untrusted {bad['type']} {bad['name']!r} is not permitted")
    tables = {str(r["name"]) for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    missing = REQUIRED_TABLES - tables
    if missing:
        raise ValueError(f"not a source-search database; missing tables: {sorted(missing)}")
