"""Pass 2: Resumable GPU CLAP audio embedding indexer (strictly read-only on audio files)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from math import gcd
from pathlib import Path
from typing import Any

import av
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import ClapModel, ClapProcessor

from indexer import DEFAULT_CLAP_MODEL
from indexer.db import connect_db

TARGET_SR = 48000
_STOP_REQUESTED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[signal {signum}] Stopping cleanly after current batch...", flush=True)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _extract_feature_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    return out[0]


def _decode_with_pyav(path: str, duration_sec: float | None, clip_sec: float) -> np.ndarray:
    target_samples = int(clip_sec * TARGET_SR)
    chunks: list[np.ndarray] = []
    collected = 0

    with av.open(path) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("No audio stream found")
        stream = audio_streams[0]

        if duration_sec and duration_sec > clip_sec + 5.0 and stream.time_base is not None:
            offset_sec = duration_sec * 0.35
            try:
                seek_ts = int(offset_sec / float(stream.time_base))
                container.seek(seek_ts, stream=stream, backward=True)
            except Exception:
                pass

        resampler = av.audio.resampler.AudioResampler(
            format="fltp", layout="mono", rate=TARGET_SR
        )

        for frame in container.decode(stream):
            resampled = resampler.resample(frame)
            for rf in resampled:
                arr = rf.to_ndarray()
                mono = arr[0] if arr.ndim == 2 else arr
                mono = np.asarray(mono, dtype=np.float32)
                if mono.size == 0:
                    continue
                chunks.append(mono)
                collected += mono.size
                if collected >= target_samples:
                    break
            if collected >= target_samples:
                break

        # If seek jumped past decodable frames, retry from start once
        if collected == 0 and duration_sec and duration_sec > clip_sec + 5.0:
            container.seek(0)
            resampler = av.audio.resampler.AudioResampler(
                format="fltp", layout="mono", rate=TARGET_SR
            )
            for frame in container.decode(stream):
                resampled = resampler.resample(frame)
                for rf in resampled:
                    arr = rf.to_ndarray()
                    mono = arr[0] if arr.ndim == 2 else arr
                    mono = np.asarray(mono, dtype=np.float32)
                    if mono.size == 0:
                        continue
                    chunks.append(mono)
                    collected += mono.size
                    if collected >= target_samples:
                        break
                if collected >= target_samples:
                    break

    if not chunks:
        raise ValueError("Decoded 0 audio samples")
    wav = np.concatenate(chunks)
    if wav.size > target_samples:
        wav = wav[:target_samples]
    elif wav.size < target_samples:
        wav = np.pad(wav, (0, target_samples - wav.size))
    return wav


def _decode_with_soundfile(path: str, duration_sec: float | None, clip_sec: float) -> np.ndarray:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if mono.size == 0:
        raise ValueError("Empty audio file")
    if duration_sec and duration_sec > clip_sec + 5.0:
        start = int(mono.size * 0.35)
        span = int(clip_sec * sr)
        if start + span <= mono.size:
            mono = mono[start : start + span]
    if sr != TARGET_SR:
        g = gcd(int(sr), TARGET_SR)
        mono = resample_poly(mono, TARGET_SR // g, int(sr) // g).astype(np.float32)
    target_samples = int(clip_sec * TARGET_SR)
    if mono.size > target_samples:
        mono = mono[:target_samples]
    elif mono.size < target_samples:
        mono = np.pad(mono, (0, target_samples - mono.size))
    return mono


def decode_clip(
    item: tuple[int, str, float | None], clip_sec: float
) -> tuple[int, np.ndarray | None, str | None]:
    track_id, path, duration_sec = item
    try:
        wav = _decode_with_pyav(path, duration_sec, clip_sec)
        return track_id, wav, None
    except Exception as av_exc:  # noqa: BLE001
        try:
            wav = _decode_with_soundfile(path, duration_sec, clip_sec)
            return track_id, wav, None
        except Exception as sf_exc:  # noqa: BLE001
            return (
                track_id,
                None,
                f"pyav={type(av_exc).__name__}: {av_exc} | sf={type(sf_exc).__name__}: {sf_exc}"[
                    :300
                ],
            )


def _write_progress(progress_path: Path, payload: dict[str, Any]) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = progress_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, progress_path)


def load_clap(model_id: str, hf_cache: str, local_only: bool, device: str):
    processor = ClapProcessor.from_pretrained(
        model_id, cache_dir=hf_cache, local_files_only=local_only
    )
    model = ClapModel.from_pretrained(
        model_id, cache_dir=hf_cache, local_files_only=local_only
    )
    model.eval()
    model.to(device)
    return processor, model


def download_only(model_id: str, hf_cache: str) -> None:
    Path(hf_cache).mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Downloading {model_id} into {hf_cache} (device={device})...", flush=True)
    processor, model = load_clap(model_id, hf_cache, local_only=False, device=device)
    dummy_audio = np.zeros(TARGET_SR * 2, dtype=np.float32)
    inputs = processor(audio=[dummy_audio], sampling_rate=TARGET_SR, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        feats = _extract_feature_tensor(model.get_audio_features(**inputs))
    print(f"OK! Audio embedding shape: {tuple(feats.shape)} on {device}", flush=True)


def run_embed(args: argparse.Namespace) -> None:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    if args.download_only:
        download_only(args.model, args.hf_cache)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("[warn] CUDA unavailable; falling back to CPU.", flush=True)

    conn = connect_db(args.db)
    total_tracks = conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]

    if args.retry_errors:
        query = """
            SELECT t.id, t.path, t.duration_sec
            FROM tracks t
            JOIN track_embeddings e ON t.id = e.track_id
            WHERE e.status = 'error'
            ORDER BY t.id
        """
    else:
        query = """
            SELECT t.id, t.path, t.duration_sec
            FROM tracks t
            LEFT JOIN track_embeddings e ON t.id = e.track_id
            WHERE e.track_id IS NULL
            ORDER BY t.id
        """
    if args.limit is not None:
        query += f" LIMIT {int(args.limit)}"

    pending = [(r["id"], r["path"], r["duration_sec"]) for r in conn.execute(query).fetchall()]
    already_done = conn.execute(
        "SELECT COUNT(*) FROM track_embeddings WHERE status = 'ok'"
    ).fetchone()[0]
    already_errors = conn.execute(
        "SELECT COUNT(*) FROM track_embeddings WHERE status = 'error'"
    ).fetchone()[0]

    print(
        f"Total tracks: {total_tracks:,} | Already ok: {already_done:,} | "
        f"Prior errors: {already_errors:,} | Pending this run: {len(pending):,}",
        flush=True,
    )
    if not pending:
        conn.close()
        return

    print(f"Loading {args.model} (local_only={args.local_only}, device={device})...", flush=True)
    processor, model = load_clap(args.model, args.hf_cache, args.local_only, device)

    progress_path = Path(args.progress)
    t0 = time.perf_counter()
    session_ok = 0
    session_err = 0

    upsert_sql = """
        INSERT INTO track_embeddings (track_id, model_id, dim, embedding, status, error_msg, embedded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(track_id) DO UPDATE SET
            model_id=excluded.model_id,
            dim=excluded.dim,
            embedding=excluded.embedding,
            status=excluded.status,
            error_msg=excluded.error_msg,
            embedded_at=excluded.embedded_at
    """

    use_amp = device == "cuda"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i in range(0, len(pending), args.batch_size):
            if _STOP_REQUESTED:
                break
            chunk = pending[i : i + args.batch_size]
            decoded = list(pool.map(lambda item: decode_clip(item, args.clip_sec), chunk))

            good_ids: list[int] = []
            good_wavs: list[np.ndarray] = []
            rows: list[tuple[Any, ...]] = []
            now = _now_iso()

            for tid, wav, err in decoded:
                if wav is not None:
                    good_ids.append(tid)
                    good_wavs.append(wav)
                else:
                    rows.append((tid, args.model, 0, None, "error", err, now))
                    session_err += 1

            if good_wavs:
                inputs = processor(
                    audio=good_wavs, sampling_rate=TARGET_SR, return_tensors="pt"
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with torch.no_grad():
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            feats = _extract_feature_tensor(model.get_audio_features(**inputs))
                    else:
                        feats = _extract_feature_tensor(model.get_audio_features(**inputs))

                vecs = feats.float().cpu().numpy()
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                vecs = (vecs / norms).astype(np.float16)

                for tid, vec in zip(good_ids, vecs):
                    rows.append((tid, args.model, int(vec.shape[0]), vec.tobytes(), "ok", None, now))
                    session_ok += 1

            if rows:
                with conn:
                    conn.executemany(upsert_sql, rows)

            elapsed = time.perf_counter() - t0
            processed = session_ok + session_err
            rate = processed / elapsed if elapsed > 0 else 0.0
            remaining_total = max(0, total_tracks - (already_done + session_ok + (0 if args.retry_errors else already_errors + session_err)))
            remaining_run = len(pending) - processed
            eta_min = (remaining_run / rate / 60.0) if rate > 0 else 0.0

            payload = {
                "model": args.model,
                "device": device,
                "done": already_done + session_ok,
                "errors": (already_errors - session_ok) if args.retry_errors else (already_errors + session_err),
                "remaining": remaining_total,
                "total": total_tracks,
                "session_processed": processed,
                "session_ok": session_ok,
                "session_errors": session_err,
                "tracks_per_sec": round(rate, 2),
                "eta_minutes": round(eta_min, 1),
                "stopped": _STOP_REQUESTED,
                "updated_at": now,
            }
            _write_progress(progress_path, payload)

            if processed % (args.batch_size * 5) == 0 or processed == len(pending) or _STOP_REQUESTED:
                print(
                    f"  [{processed:,}/{len(pending):,}] ok={session_ok:,} err={session_err:,} "
                    f"rate={rate:.2f} tracks/s ETA={eta_min:.1f}m",
                    flush=True,
                )

    conn.close()
    print(f"Finished. session_ok={session_ok:,}, session_err={session_err:,}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="CLAP GPU embedding indexer for NeedleDrop.")
    parser.add_argument("--db", default="data/library.db")
    parser.add_argument("--hf-cache", default="data/hf_cache")
    parser.add_argument("--progress", default="data/embed_progress.json")
    parser.add_argument("--model", default=DEFAULT_CLAP_MODEL)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--clip-sec", type=float, default=10.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    run_embed(args)


if __name__ == "__main__":
    main()
