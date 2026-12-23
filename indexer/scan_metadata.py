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

from tinytag import TinyTag, UnsupportedFormatError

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


def _format_part_number(num: Any, total: Any = None) -> str | None:
    if num is None and total is None:
        return None
    n = _clean_str(num)
    if n is None:
        return None
    t = _clean_str(total)
    if t and t != "0":
        return f"{n}/{t}"
    return n


def _first_meta(meta: dict[str, str], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        val = _clean_str(meta.get(key))
        if val is not None:
            return val
    return None


def _extract_with_pyav(path: str, rec: dict[str, Any]) -> None:
    """Strictly read-only fallback via PyAV for formats outside tinytag."""
    import av

    with av.open(path, mode="r") as container:
        if container.duration is not None and container.duration > 0:
            rec["duration_sec"] = float(container.duration) / 1_000_000.0
        bit_rate = container.bit_rate
        if isinstance(bit_rate, (int, float)) and bit_rate > 0:
            rec["bitrate"] = int(bit_rate)

        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        meta: dict[str, str] = {}
        if container.metadata:
            for k, v in container.metadata.items():
                meta[k.lower()] = v
        if audio_stream is not None:
            rate = getattr(audio_stream, "rate", None)
            if isinstance(rate, (int, float)) and rate > 0:
                rec["sample_rate"] = int(rate)
            channels = getattr(audio_stream, "channels", None)
            if isinstance(channels, (int, float)) and channels > 0:
                rec["channels"] = int(channels)
            if getattr(audio_stream, "metadata", None):
                for k, v in audio_stream.metadata.items():
                    meta.setdefault(k.lower(), v)

        rec["artist"] = _first_meta(meta, ("artist",))
        rec["album_artist"] = _first_meta(meta, ("album_artist", "albumartist"))
        rec["album"] = _first_meta(meta, ("album",))
        rec["title"] = _first_meta(meta, ("title",))
        rec["track_number"] = _first_meta(meta, ("track", "tracknumber"))
        rec["disc_number"] = _first_meta(meta, ("disc", "discnumber"))
        rec["year"] = _parse_year(_first_meta(meta, ("date", "originaldate", "year")))
        rec["genre"] = _first_meta(meta, ("genre",))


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
        try:
            tag = TinyTag.get(path, image=False)
        except UnsupportedFormatError:
            _extract_with_pyav(path, rec)
        else:
            duration = getattr(tag, "duration", None)
            if isinstance(duration, (int, float)) and duration > 0:
                rec["duration_sec"] = float(duration)
            # tinytag reports bitrate in kbps; DB stores bps.
            bitrate = getattr(tag, "bitrate", None)
            if isinstance(bitrate, (int, float)) and bitrate > 0:
                rec["bitrate"] = int(round(bitrate * 1000))
            sample_rate = getattr(tag, "samplerate", None)
            if isinstance(sample_rate, (int, float)) and sample_rate > 0:
                rec["sample_rate"] = int(sample_rate)
            channels = getattr(tag, "channels", None)
            if isinstance(channels, (int, float)) and channels > 0:
                rec["channels"] = int(channels)

            rec["artist"] = _clean_str(tag.artist)
            rec["album_artist"] = _clean_str(tag.albumartist)
            rec["album"] = _clean_str(tag.album)
            rec["title"] = _clean_str(tag.title)
            rec["track_number"] = _format_part_number(tag.track, tag.track_total)
            rec["disc_number"] = _format_part_number(tag.disc, tag.disc_total)
            date_raw = _clean_str(tag.year)
            if date_raw is None:
                other = getattr(tag, "other", None)
                if other:
                    for key in ("originaldate", "date", "year"):
                        date_raw = _clean_str(other.get(key))
                        if date_raw is not None:
                            break
            rec["year"] = _parse_year(date_raw)
            rec["genre"] = _clean_str(tag.genre)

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
