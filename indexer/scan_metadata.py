"""Pass 1: Strictly read-only recursive metadata inventory into SQLite."""

from __future__ import annotations

import argparse
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mutagen

from indexer import AUDIO_EXTENSIONS
from indexer.db import connect_db

YEAR_RE = re.compile(r"(19\d{2}|20\d{2})")
BATCH_SIZE = 500


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        if not val:
            return None
        val = val[0]
    text = str(val).strip()
    return text if text else None


def _parse_year(raw: str | None) -> int | None:
    if not raw:
        return None
    m = YEAR_RE.search(raw)
    if not m:
        return None
    return int(m.group(1))


def _first_raw_tag(tags: Any, keys: tuple[str, ...]) -> str | None:
    if not tags:
        return None
    for key in keys:
        try:
            present = key in tags
        except (KeyError, ValueError, TypeError):
            continue
        if not present:
            continue
        try:
            val = tags[key]
        except (KeyError, ValueError, TypeError):
            continue
        # mutagen ASF/MP4/ID3 wrappers sometimes expose .text or .value
        if hasattr(val, "text"):
            val = val.text
        elif hasattr(val, "value"):
            val = val.value
        if isinstance(val, (list, tuple)) and val:
            item = val[0]
            if hasattr(item, "value"):
                item = item.value
            s = _clean_str(item)
        else:
            s = _clean_str(val)
        if s:
            return s
    return None


def extract_metadata(path: str, root: str) -> dict[str, Any]:
    """Read audio tags and stream properties strictly read-only."""
    rel_path = os.path.relpath(path, root)
    parts = Path(rel_path).parts
    top_folder = parts[0] if len(parts) > 1 else "(root)"
    parent_folder = os.path.dirname(rel_path) or "(root)"
    ext = os.path.splitext(path)[1].lower()

    rec: dict[str, Any] = {
        "rel_path": rel_path,
        "ext": ext,
        "duration_sec": None,
        "bitrate": None,
        "sample_rate": None,
        "channels": None,
        "artist": None,
        "album_artist": None,
        "album": None,
        "title": None,
        "track_number": None,
        "disc_number": None,
        "year": None,
        "genre": None,
        "top_folder": top_folder,
        "parent_folder": parent_folder,
        "tag_status": "missing",
        "error_msg": None,
    }

    try:
        audio = mutagen.File(path, easy=True)
        if audio is None:
            audio = mutagen.File(path)
        if audio is None:
            rec["tag_status"] = "error"
            rec["error_msg"] = "mutagen returned None (unsupported or corrupt header)"
            return rec

        info = getattr(audio, "info", None)
        if info is not None:
            length = getattr(info, "length", None)
            if isinstance(length, (int, float)) and length > 0:
                rec["duration_sec"] = float(length)
            bitrate = getattr(info, "bitrate", None)
            if isinstance(bitrate, (int, float)) and bitrate > 0:
                rec["bitrate"] = int(bitrate)
            sample_rate = getattr(info, "sample_rate", None)
            if isinstance(sample_rate, (int, float)) and sample_rate > 0:
                rec["sample_rate"] = int(sample_rate)
            channels = getattr(info, "channels", None)
            if isinstance(channels, (int, float)) and channels > 0:
                rec["channels"] = int(channels)

        tags = getattr(audio, "tags", None)
        if tags:
            rec["artist"] = _first_raw_tag(tags, ("artist", "Author", "TPE1", "\xa9ART"))
            rec["album_artist"] = _first_raw_tag(
                tags, ("albumartist", "WM/AlbumArtist", "TPE2", "aART")
            )
            rec["album"] = _first_raw_tag(tags, ("album", "WM/AlbumTitle", "TALB", "\xa9alb"))
            rec["title"] = _first_raw_tag(tags, ("title", "Title", "TIT2", "\xa9nam"))
            rec["track_number"] = _first_raw_tag(
                tags, ("tracknumber", "WM/TrackNumber", "TRCK", "trkn")
            )
            rec["disc_number"] = _first_raw_tag(
                tags, ("discnumber", "WM/PartOfSet", "TPOS", "disk")
            )
            date_raw = _first_raw_tag(
                tags, ("date", "originaldate", "year", "WM/Year", "TDRC", "TYER", "\xa9day")
            )
            rec["year"] = _parse_year(date_raw)
            rec["genre"] = _first_raw_tag(tags, ("genre", "WM/Genre", "TCON", "\xa9gen"))

        if rec["artist"] and rec["title"]:
            rec["tag_status"] = "ok"
        elif rec["artist"] or rec["title"] or rec["album"]:
            rec["tag_status"] = "partial"
        else:
            rec["tag_status"] = "missing"

    except Exception as exc:  # noqa: BLE001
        rec["tag_status"] = "error"
        rec["error_msg"] = f"{type(exc).__name__}: {exc}"[:300]

    return rec


def iter_files(root: str):
    """Yield DirEntry objects recursively while skipping unreadable folders."""
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            yield entry
                    except OSError as exc:
                        print(f"[warn] Skipping entry {entry.path}: {exc}")
        except OSError as exc:
            print(f"[warn] Skipping directory {current}: {exc}")


UPSERT_SQL = """
INSERT INTO tracks (
    path, rel_path, ext, size_bytes, mtime,
    duration_sec, bitrate, sample_rate, channels,
    artist, album_artist, album, title, track_number, disc_number,
    year, genre, top_folder, parent_folder,
    tag_status, error_msg, indexed_at
) VALUES (
    :path, :rel_path, :ext, :size_bytes, :mtime,
    :duration_sec, :bitrate, :sample_rate, :channels,
    :artist, :album_artist, :album, :title, :track_number, :disc_number,
    :year, :genre, :top_folder, :parent_folder,
    :tag_status, :error_msg, :indexed_at
)
ON CONFLICT(path) DO UPDATE SET
    rel_path=excluded.rel_path,
    ext=excluded.ext,
    size_bytes=excluded.size_bytes,
    mtime=excluded.mtime,
    duration_sec=excluded.duration_sec,
    bitrate=excluded.bitrate,
    sample_rate=excluded.sample_rate,
    channels=excluded.channels,
    artist=excluded.artist,
    album_artist=excluded.album_artist,
    album=excluded.album,
    title=excluded.title,
    track_number=excluded.track_number,
    disc_number=excluded.disc_number,
    year=excluded.year,
    genre=excluded.genre,
    top_folder=excluded.top_folder,
    parent_folder=excluded.parent_folder,
    tag_status=excluded.tag_status,
    error_msg=excluded.error_msg,
    indexed_at=excluded.indexed_at
"""


def scan_library(root: str, db_path: str, force: bool = False) -> None:
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise SystemExit(f"Root directory does not exist: {root}")

    conn = connect_db(db_path)
    t0 = time.perf_counter()

    existing: dict[str, tuple[int, float]] = {}
    if not force:
        for row in conn.execute("SELECT path, size_bytes, mtime FROM tracks"):
            existing[row["path"]] = (row["size_bytes"], row["mtime"])
        print(f"Loaded {len(existing):,} existing tracks from {db_path}")

    non_audio_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    batch: list[dict[str, Any]] = []
    scanned_audio = 0
    skipped_audio = 0
    errors = 0
    now = _now_iso()

    for entry in iter_files(root):
        ext = os.path.splitext(entry.name)[1].lower()
        try:
            st = entry.stat(follow_symlinks=False)
        except OSError as exc:
            print(f"[warn] Stat failed {entry.path}: {exc}")
            continue

        if ext not in AUDIO_EXTENSIONS:
            key = ext if ext else "(no ext)"
            non_audio_counts[key][0] += 1
            non_audio_counts[key][1] += st.st_size
            continue

        prev = existing.get(entry.path)
        if not force and prev is not None and prev[0] == st.st_size and abs(prev[1] - st.st_mtime) < 1e-3:
            skipped_audio += 1
            continue

        rec = extract_metadata(entry.path, root)
        rec["path"] = entry.path
        rec["size_bytes"] = st.st_size
        rec["mtime"] = st.st_mtime
        rec["indexed_at"] = now
        if rec["tag_status"] == "error":
            errors += 1

        batch.append(rec)
        scanned_audio += 1

        if len(batch) >= BATCH_SIZE:
            with conn:
                conn.executemany(UPSERT_SQL, batch)
            batch.clear()
            elapsed = time.perf_counter() - t0
            rate = scanned_audio / elapsed if elapsed > 0 else 0
            print(
                f"  indexed {scanned_audio:,} (skipped {skipped_audio:,}, errors {errors:,}) "
                f"- {rate:,.1f} tracks/s - {elapsed:.1f}s",
                flush=True,
            )

    if batch:
        with conn:
            conn.executemany(UPSERT_SQL, batch)
        batch.clear()

    with conn:
        conn.execute("DELETE FROM non_audio_files")
        conn.executemany(
            "INSERT INTO non_audio_files (ext, count, total_bytes) VALUES (?, ?, ?)",
            [(ext, counts[0], counts[1]) for ext, counts in sorted(non_audio_counts.items())],
        )

    elapsed = time.perf_counter() - t0
    total_non_audio = sum(c[0] for c in non_audio_counts.values())
    print(
        f"\nDone in {elapsed:.1f}s | audio indexed: {scanned_audio:,} | "
        f"unchanged skipped: {skipped_audio:,} | tag errors: {errors:,} | "
        f"non-audio files: {total_non_audio:,}",
        flush=True,
    )
    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only audio metadata scanner for NeedleDrop.")
    parser.add_argument("--root", required=True, help="Root music folder to scan (read-only).")
    parser.add_argument("--db", default="data/library.db", help="Path to SQLite index DB.")
    parser.add_argument("--force", action="store_true", help="Rescan even unchanged files.")
    args = parser.parse_args()
    scan_library(args.root, args.db, force=args.force)


if __name__ == "__main__":
    main()
