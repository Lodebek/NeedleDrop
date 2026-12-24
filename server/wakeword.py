"""100% offline, toggleable 'Hey DJ' wake-word listener powered by Vosk constrained grammar."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from collections import deque
from math import gcd
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.signal import resample_poly

try:
    import sounddevice as sd

    SD_AVAILABLE = True
except Exception:  # noqa: BLE001
    SD_AVAILABLE = False

try:
    from vosk import KaldiRecognizer, Model as VoskModel, SetLogLevel

    SetLogLevel(-1)
    VOSK_AVAILABLE = True
except Exception:  # noqa: BLE001
    VOSK_AVAILABLE = False

TARGET_SR = 16000
WAKE_PHRASES = ["hey dj", "hey needledrop"]
WAKE_TOKEN_SEQUENCES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("hey", "dj"), "hey dj"),
    (("hey", "d", "j"), "hey dj"),
    (("hey", "dee", "jay"), "hey dj"),
    (("hey", "deejay"), "hey dj"),
    (("hey", "needledrop"), "hey needledrop"),
    (("hey", "needle", "drop"), "hey needledrop"),
)
# Soft-"h" variants ("a dj") accepted ONLY when immediately followed by a music command verb
SOFT_H_SEQUENCES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("a", "dj"), "hey dj"),
    (("a", "d", "j"), "hey dj"),
    (("ay", "dj"), "hey dj"),
    (("eh", "dj"), "hey dj"),
    (("a", "deejay"), "hey dj"),
)
COMMAND_VERBS = {
    "play", "put", "pause", "stop", "skip", "next", "bridge", "give",
    "switch", "resume", "star", "queue", "blame", "try", "spin", "nope",
    "generate", "make", "create", "build", "compose", "riff", "write",
    "synthesize", "keep", "save", "trash", "delete", "ban", "unpause",
    "segue", "something", "remix", "improvise", "jam",
}
MIN_WORD_CONF = 0.50
MIN_AVG_CONF = 0.62
RING_MAX_CHUNKS = 60  # ~12 seconds at 200ms per chunk


class WakeWordListener:
    """Listens locally for 'Hey DJ' with ~1-2% CPU, auto-releases mic on trigger or during calls/YouTube."""

    def __init__(
        self,
        model_dir: str = "data/vosk-model-small-en-us-0.15",
        config_path: str = "data/wakeword.json",
        get_device: Callable[[], int | None] | None = None,
        is_paused_external: Callable[[], str | None] | None = None,
        on_trigger: Callable[[str, np.ndarray | None, str], None] | None = None,
        on_state: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.config_path = Path(config_path)
        self.get_device = get_device
        self.is_paused_external = is_paused_external
        self.on_trigger = on_trigger
        self.on_state = on_state

        self._lock = threading.Lock()
        self.enabled: bool = self._load_enabled()
        self.active: bool = False
        self.paused_reason: str | None = None
        self.last_trigger: str | None = None
        self.last_error: str | None = None

        self._model: Any = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream_released = threading.Event()
        self._stream_released.set()
        self._force_pause_until: float = 0.0
        self._last_trigger_ts: float = 0.0

    def _load_enabled(self) -> bool:
        if not self.config_path.exists():
            return True
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            return bool(data.get("enabled", True))
        except Exception:  # noqa: BLE001
            return True

    def _save_enabled(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"enabled": self.enabled}, indent=2), encoding="utf-8")
        os.replace(tmp, self.config_path)

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "available": bool(SD_AVAILABLE and VOSK_AVAILABLE and self.model_dir.is_dir()),
                "enabled": self.enabled,
                "active": self.active,
                "paused_reason": self.paused_reason,
                "phrases": WAKE_PHRASES,
                "last_trigger": self.last_trigger,
                "last_error": self.last_error,
            }

    def _emit_state(self) -> None:
        if self.on_state:
            try:
                self.on_state(self.get_state())
            except Exception:  # noqa: BLE001
                pass

    def set_enabled(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            self.enabled = bool(enabled)
            self._save_enabled()
        st = self.get_state()
        self._emit_state()
        return st

    def pause_and_release(self, hold_sec: float = 0.8, wait_timeout: float = 0.6) -> None:
        """Temporarily pause wake-word capture and wait until PortAudio stream is closed."""
        self._force_pause_until = max(self._force_pause_until, time.monotonic() + hold_sec)
        self._stream_released.wait(timeout=wait_timeout)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="wakeword-vosk", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        if not (VOSK_AVAILABLE and self.model_dir.is_dir()):
            raise RuntimeError("Vosk or model directory unavailable")
        self._model = VoskModel(str(self.model_dir))
        return self._model

    def _match_strict_wake(self, res: dict[str, Any]) -> tuple[str | None, float, str, float]:
        """Match high-confidence finalized wake phrase in full-vocabulary Vosk output.

        Returns (label, avg_conf, trailing_text, wake_end_time_sec).
        """
        words = res.get("result") or []
        if not words:
            return None, 0.0, "", 0.0
        toks = [str(w.get("word") or "").lower().strip() for w in words]
        confs = [float(w.get("conf", 0.0)) for w in words]
        n = len(toks)

        for seq, label in WAKE_TOKEN_SEQUENCES:
            k = len(seq)
            if n < k:
                continue
            for i in range(n - k + 1):
                if tuple(toks[i : i + k]) != seq:
                    continue
                # Reject if buried deep inside a long unrelated sentence (>8 words)
                if n > 8 and i > 2:
                    continue
                span_confs = confs[i : i + k]
                avg_conf = sum(span_confs) / k
                if min(span_confs) >= MIN_WORD_CONF and avg_conf >= MIN_AVG_CONF:
                    trailing = " ".join(toks[i + k :]).strip()
                    wake_end = float(words[i + k - 1].get("end", 0.0))
                    return label, avg_conf, trailing, wake_end

        for seq, label in SOFT_H_SEQUENCES:
            k = len(seq)
            if n <= k:
                continue
            for i in range(min(3, n - k)):
                if tuple(toks[i : i + k]) != seq:
                    continue
                next_word = toks[i + k]
                if next_word not in COMMAND_VERBS:
                    continue
                span_confs = confs[i : i + k]
                avg_conf = sum(span_confs) / k
                if min(span_confs) >= MIN_WORD_CONF and avg_conf >= MIN_AVG_CONF:
                    trailing = " ".join(toks[i + k :]).strip()
                    wake_end = float(words[i + k - 1].get("end", 0.0))
                    return label, avg_conf, trailing, wake_end
        return None, 0.0, "", 0.0

    def _open_stream(self, audio_q: queue.Queue[np.ndarray]):
        dev = self.get_device() if self.get_device else None

        def callback(indata: np.ndarray, _frames: int, _time_info: Any, _status: Any) -> None:
            chunk = indata[:, 0].copy()
            try:
                audio_q.put_nowait(chunk)
            except queue.Full:
                try:
                    audio_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    audio_q.put_nowait(chunk)
                except queue.Full:
                    pass

        try:
            stream = sd.InputStream(
                device=dev,
                samplerate=TARGET_SR,
                channels=1,
                dtype="int16",
                blocksize=3200,  # 200ms
                callback=callback,
            )
            stream.start()
            return stream, TARGET_SR
        except Exception:
            info = sd.query_devices(dev if dev is not None else sd.default.device[0])
            native_sr = int(info.get("default_samplerate", 48000))
            stream = sd.InputStream(
                device=dev,
                samplerate=native_sr,
                channels=1,
                dtype="int16",
                blocksize=max(512, int(native_sr * 0.2)),
                callback=callback,
            )
            stream.start()
            return stream, native_sr

    def _set_status(self, active: bool, reason: str | None, err: str | None = None) -> None:
        changed = False
        with self._lock:
            if self.active != active or self.paused_reason != reason or self.last_error != err:
                self.active = active
                self.paused_reason = reason
                self.last_error = err
                changed = True
        if changed:
            self._emit_state()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            if not (SD_AVAILABLE and VOSK_AVAILABLE and self.model_dir.is_dir()):
                self._set_status(False, "unavailable", "Vosk model not ready")
                self._stop_event.wait(1.0)
                continue

            if not self.enabled:
                self._set_status(False, "disabled", None)
                self._stop_event.wait(0.25)
                continue

            if time.monotonic() < self._force_pause_until:
                self._set_status(False, "voice", None)
                self._stop_event.wait(0.1)
                continue

            ext_reason = self.is_paused_external() if self.is_paused_external else None
            if ext_reason:
                self._set_status(False, ext_reason, None)
                self._stop_event.wait(0.2)
                continue

            # Load model & open mic stream strictly while allowed
            try:
                model = self._ensure_model()
                # Full English vocabulary prevents forcing random dictation into wake phrases
                rec = KaldiRecognizer(model, TARGET_SR)
                rec.SetWords(True)
                audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=40)
                self._stream_released.clear()
                stream, native_sr = self._open_stream(audio_q)
            except Exception as exc:  # noqa: BLE001
                self._stream_released.set()
                self._set_status(False, "error", f"{type(exc).__name__}: {exc}"[:200])
                self._stop_event.wait(1.5)
                continue

            self._set_status(True, None, None)
            triggered_phrase: str | None = None
            triggered_wav: np.ndarray | None = None
            triggered_trailing: str = ""
            open_dev = self.get_device() if self.get_device else None
            # Rolling ring buffer of raw float32 16kHz chunks: (start_sec, end_sec, f32_chunk)
            ring: deque[tuple[float, float, np.ndarray]] = deque(maxlen=RING_MAX_CHUNKS)
            stream_sec: float = 0.0
            quiet_chunks: int = 0
            debug_wake = os.environ.get("NEEDLEDROP_WAKE_DEBUG") == "1"

            try:
                while not self._stop_event.is_set():
                    if not self.enabled or time.monotonic() < self._force_pause_until:
                        break
                    if self.is_paused_external and self.is_paused_external():
                        break
                    if self.get_device and self.get_device() != open_dev:
                        break

                    try:
                        chunk = audio_q.get(timeout=0.15)
                    except queue.Empty:
                        continue

                    if chunk.size == 0:
                        continue

                    # Always resample to 16kHz float32 and feed EVERY chunk (including silence!)
                    # so Vosk receives both quiet far-field speech and silence for endpointing.
                    f32 = chunk.astype(np.float32) / 32768.0
                    if native_sr != TARGET_SR:
                        g = gcd(int(native_sr), TARGET_SR)
                        f32 = resample_poly(f32, TARGET_SR // g, int(native_sr) // g).astype(np.float32)

                    dur_s = f32.size / float(TARGET_SR)
                    ring.append((stream_sec, stream_sec + dur_s, f32))
                    stream_sec += dur_s

                    # Gentle soft gain for quiet webcam mics (capped at 12x so room hiss stays low)
                    rms = float(np.sqrt(np.mean(np.square(f32))))
                    if rms >= 0.0012:
                        quiet_chunks = 0
                    else:
                        quiet_chunks += 1
                        if quiet_chunks > 10:
                            # Skip neural decoding during sustained silence (~2s trailing kept for endpointing)
                            continue
                    gain = min(12.0, 0.08 / rms) if rms > 0.0015 else 4.0
                    boosted = np.clip(f32 * gain * 32768.0, -32768.0, 32767.0).astype(np.int16)

                    if rec.AcceptWaveform(boosted.tobytes()):
                        res = json.loads(rec.Result())
                        txt = (res.get("text") or "").strip()
                        if txt and debug_wake:
                            words_dbg = [
                                (w.get("word"), round(float(w.get("conf", 0.0)), 2))
                                for w in (res.get("result") or [])[:8]
                            ]
                            print(f"[wake-vosk] text={txt!r} words={words_dbg}", flush=True)
                        hit, avg_conf, trailing, wake_end = self._match_strict_wake(res)
                        if hit and (time.monotonic() - self._last_trigger_ts) >= 3.0:
                            trailing_words = trailing.split()
                            wav_slice: np.ndarray | None = None
                            if len(trailing_words) >= 2 and ring:
                                slice_start = max(0.0, wake_end - 0.15)
                                parts = [c for s0, s1, c in ring if s1 >= slice_start]
                                if parts:
                                    wav_slice = np.concatenate(parts).astype(np.float32)
                            mode_str = f"one-breath trailing={trailing!r}" if wav_slice is not None else "two-step"
                            print(
                                f"[wake] MATCH {hit!r} (conf={avg_conf:.2f}, {mode_str})",
                                flush=True,
                            )
                            self._last_trigger_ts = time.monotonic()
                            triggered_phrase = hit
                            triggered_wav = wav_slice
                            triggered_trailing = trailing
                            with self._lock:
                                self.last_trigger = hit
                            break
            except Exception as exc:  # noqa: BLE001
                self._set_status(False, "error", f"{type(exc).__name__}: {exc}"[:200])
            finally:
                try:
                    stream.stop()
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
                self._stream_released.set()
                self._set_status(False, "voice" if triggered_phrase else None, None)

            if triggered_phrase:
                # Hold paused briefly so faster-whisper cleanly takes ownership if two-step
                self._force_pause_until = time.monotonic() + (0.6 if triggered_wav is not None else 1.2)
                if self.on_trigger:
                    try:
                        self.on_trigger(triggered_phrase, triggered_wav, triggered_trailing)
                    except Exception:  # noqa: BLE001
                        pass
                self._stop_event.wait(0.1)
