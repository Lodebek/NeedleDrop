"""Read-only PyAV mobile audio transcoder with bounded LRU disk cache."""

from __future__ import annotations

import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PASSTHROUGH_EXTS = {".mp3", ".m4a", ".aac", ".ogg", ".opus"}
ALEXA_PASSTHROUGH_EXTS = {".mp3", ".m4a", ".aac"}

_locks_guard = threading.Lock()
_track_locks: dict[str, threading.Lock] = {}
_prefetch_guard = threading.Lock()
_prefetch_pending: set[str] = set()
_prefetch_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="nd-prefetch")


def _safe_cache_key(track_id: int | str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", str(track_id))[:64]


def _get_lock(key: str) -> threading.Lock:
    with _locks_guard:
        lk = _track_locks.get(key)
        if lk is None:
            lk = threading.Lock()
            _track_locks[key] = lk
        return lk


def _prune_cache(cache_path: Path, max_files: int) -> None:
    try:
        entries = [p for p in cache_path.glob("*_160k.mp3") if p.is_file()]
        if len(entries) <= max_files:
            return
        entries.sort(key=lambda p: p.stat().st_mtime)
        for victim in entries[: len(entries) - max_files]:
            try:
                victim.unlink()
            except OSError:
                pass
    except OSError:
        pass


def is_mobile_audio_cached(
    track_id: int | str,
    src_ext: str,
    cache_dir: str = "data/transcode_cache",
    passthrough_exts: set[str] | None = None,
) -> bool:
    """Return True if source extension passes through directly or cached MP3 exists and is non-empty."""
    ext = (src_ext or "").lower()
    allowed = passthrough_exts if passthrough_exts is not None else PASSTHROUGH_EXTS
    if ext in allowed:
        return True
    key = _safe_cache_key(track_id)
    dst = Path(cache_dir) / f"{key}_160k.mp3"
    return dst.is_file() and dst.stat().st_size > 0


def get_mobile_audio_path(
    track_id: int | str,
    src_path: str,
    src_ext: str,
    cache_dir: str = "data/transcode_cache",
    max_files: int = 25,
    bitrate: int = 160_000,
    passthrough_exts: set[str] | None = None,
) -> tuple[str, str]:
    """Return a cellular-friendly MP3 path for lossless/large files, strictly read-only on source."""
    ext = (src_ext or "").lower()
    allowed = passthrough_exts if passthrough_exts is not None else PASSTHROUGH_EXTS
    if ext in allowed:
        return src_path, ext

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    key = _safe_cache_key(track_id)
    dst = cache_path / f"{key}_160k.mp3"

    lock = _get_lock(key)
    with lock:
        if dst.is_file() and dst.stat().st_size > 0:
            try:
                now = time.time()
                os.utime(dst, (now, now))
            except OSError:
                pass
            return str(dst.resolve()), ".mp3"

        import av

        t0 = time.monotonic()
        tmp = cache_path / f"{key}_160k.mp3.tmp"
        try:
            with av.open(src_path, mode="r") as inp:
                in_stream = next((s for s in inp.streams if s.type == "audio"), None)
                if in_stream is None:
                    return src_path, ext
                in_ch = getattr(in_stream, "channels", 2) or 2
                layout = "mono" if in_ch == 1 else "stereo"
                resampler = av.audio.resampler.AudioResampler(
                    format="s16p", layout=layout, rate=44100
                )

                with av.open(str(tmp), mode="w", format="mp3") as out:
                    out_stream = out.add_stream("libmp3lame", rate=44100)
                    out_stream.bit_rate = bitrate
                    out_stream.layout = layout

                    for frame in inp.decode(in_stream):
                        for resampled in resampler.resample(frame):
                            for pkt in out_stream.encode(resampled):
                                out.mux(pkt)
                    for resampled in resampler.resample(None):
                        for pkt in out_stream.encode(resampled):
                            out.mux(pkt)
                    for pkt in out_stream.encode(None):
                        out.mux(pkt)

            os.replace(tmp, dst)
            _prune_cache(cache_path, max_files=max_files)
            dt = time.monotonic() - t0
            if dt >= 1.5:
                sz = dst.stat().st_size if dst.is_file() else 0
                print(f"[audio] Transcoded {key} ({ext} -> 160k mp3) in {dt:.2f}s ({sz} bytes)", flush=True)
            return str(dst.resolve()), ".mp3"
        except Exception as exc:  # noqa: BLE001
            print(f"[transcode] Failed for track {track_id} ({ext}): {type(exc).__name__}: {exc}", flush=True)
            try:
                if tmp.is_file():
                    tmp.unlink()
            except OSError:
                pass
            return src_path, ext


def prefetch_mobile_audio(
    track_id: int | str,
    src_path: str,
    src_ext: str,
    cache_dir: str = "data/transcode_cache",
    max_files: int = 25,
    bitrate: int = 160_000,
    passthrough_exts: set[str] | None = None,
) -> bool:
    """Queue background FLAC/WAV -> 160k MP3 transcode if not already cached. Returns True if queued."""
    ext = (src_ext or "").lower()
    allowed = passthrough_exts if passthrough_exts is not None else PASSTHROUGH_EXTS
    if ext in allowed or not os.path.isfile(src_path):
        return False
    key = _safe_cache_key(track_id)
    dst = Path(cache_dir) / f"{key}_160k.mp3"
    if dst.is_file() and dst.stat().st_size > 0:
        return False
    with _prefetch_guard:
        if key in _prefetch_pending:
            return False
        _prefetch_pending.add(key)

    def _job() -> None:
        try:
            get_mobile_audio_path(
                track_id,
                src_path,
                ext,
                cache_dir=cache_dir,
                max_files=max_files,
                bitrate=bitrate,
                passthrough_exts=allowed,
            )
        finally:
            with _prefetch_guard:
                _prefetch_pending.discard(key)

    _prefetch_pool.submit(_job)
    return True
