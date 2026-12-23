"""SQLite schema and connection helpers for the NeedleDrop library index."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    rel_path TEXT NOT NULL,
    ext TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    mtime REAL NOT NULL,
    duration_sec REAL,
    bitrate INTEGER,
    sample_rate INTEGER,
    channels INTEGER,
    artist TEXT,
    album_artist TEXT,
    album TEXT,
    title TEXT,
    track_number TEXT,
    disc_number TEXT,
    year INTEGER,
    genre TEXT,
    top_folder TEXT,
    parent_folder TEXT,
    tag_status TEXT NOT NULL,
    error_msg TEXT,
    indexed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS non_audio_files (
    ext TEXT PRIMARY KEY,
    count INTEGER NOT NULL,
    total_bytes INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS track_embeddings (
    track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    dim INTEGER NOT NULL,
    embedding BLOB,
    status TEXT NOT NULL,
    error_msg TEXT,
    embedded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY,
    track_id INTEGER REFERENCES tracks(id) ON DELETE CASCADE,
    event TEXT NOT NULL,
    session_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tracks_artist ON tracks(artist);
CREATE INDEX IF NOT EXISTS idx_tracks_album_artist ON tracks(album_artist);
CREATE INDEX IF NOT EXISTS idx_tracks_genre ON tracks(genre);
CREATE INDEX IF NOT EXISTS idx_tracks_year ON tracks(year);
CREATE INDEX IF NOT EXISTS idx_tracks_top_folder ON tracks(top_folder);
CREATE INDEX IF NOT EXISTS idx_tracks_tag_status ON tracks(tag_status);
CREATE INDEX IF NOT EXISTS idx_embeddings_status ON track_embeddings(status);
"""


def connect_db(db_path: str | Path) -> sqlite3.Connection:
    """Open (and initialize) the SQLite database with WAL mode enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn
