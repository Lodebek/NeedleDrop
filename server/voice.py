"""100% local, on-demand voice dictation (sounddevice + faster-whisper base.en on CPU)."""

from __future__ import annotations

import importlib.util
import json
import os
import queue
import threading
import time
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

# Avoid importing faster_whisper/ctranslate2 at module import time (~2.3 GB commit on Windows).
WHISPER_AVAILABLE = importlib.util.find_spec("faster_whisper") is not None

TARGET_SR = 16000
INITIAL_PROMPT = (
    "Miles Davis, Tomita, Yes, Jethro Tull, Cake, Grateful Dead, Gorillaz, Rush, "
    "The Beatles, Robin Trower, Hans Zimmer, Blue Oyster Cult, Everclear, bridge, "
    "skip, nope, pause, play, star, love this, jazz, rock, synth, ambient, funk, blues."
)


class LocalVoiceListener:
    """Opens the mic strictly on demand, stops on silence/timeout/second press, transcribes on CPU."""

    def __init__(
        self,
        cache_dir: str = "data/hf_cache",
        config_path: str = "data/voice.json",
        model_name: str = "small.en",
        on_event: Callable[[dict[str, Any]], None] | None = None,
        ml_worker: Any = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.config_path = Path(config_path)
        self.model_name = model_name
        self.on_event = on_event
        self.ml_worker = ml_worker

        self._lock = threading.Lock()
        self._model: Any = None
        self._model_loading: bool = False
        self._model_error: str | None = None

        self.status: str = "idle"  # idle | listening | transcribing
        self.selected_device: int | None = self._load_config()

        self._worker: threading.Thread | None = None
        self._stop_flag = threading.Event()
        self._cancel_flag = threading.Event()

    def _load_config(self) -> int | None:
        if not self.config_path.exists():
            return None
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            idx = data.get("device_index")
            return int(idx) if idx is not None else None
        except Exception:  # noqa: BLE001
            return None

    def _save_config(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"device_index": self.selected_device}, indent=2), encoding="utf-8")
        os.replace(tmp, self.config_path)

    def _emit(self, payload: dict[str, Any]) -> None:
        if self.on_event:
            try:
                self.on_event({"type": "voice", **payload})
            except Exception:  # noqa: BLE001
                pass

    def _ensure_model(self) -> Any:
        with self._lock:
            if self._model is not None:
                return self._model
            if not WHISPER_AVAILABLE:
                raise RuntimeError("faster-whisper not installed")
            self._model_loading = True
        try:
            from faster_whisper import WhisperModel

            model = WhisperModel(
                self.model_name,
                device="cpu",
                compute_type="int8",
                cpu_threads=2,
                download_root=self.cache_dir,
                local_files_only=True,
            )
            with self._lock:
                self._model = model
                self._model_error = None
            return model
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._model_error = f"{type(exc).__name__}: {exc}"[:200]
            raise
        finally:
            with self._lock:
                self._model_loading = False

    def preload_async(self) -> None:
        if not WHISPER_AVAILABLE:
            return
        threading.Thread(target=self._safe_preload, name="whisper-preload", daemon=True).start()

    def _safe_preload(self) -> None:
        try:
            self._ensure_model()
        except Exception:  # noqa: BLE001
            pass

    def list_devices(self) -> dict[str, Any]:
        devices: list[dict[str, Any]] = []
        default_in: int | None = None
        if SD_AVAILABLE:
            try:
                dflt = sd.default.device
                if dflt is not None and dflt[0] is not None and int(dflt[0]) >= 0:
                    default_in = int(dflt[0])
            except Exception:  # noqa: BLE001
                default_in = None
            try:
                hostapis = sd.query_hostapis()
                for idx, d in enumerate(sd.query_devices()):
                    if d.get("max_input_channels", 0) <= 0:
                        continue
                    ha_idx = d.get("hostapi", 0)
                    ha_name = hostapis[ha_idx]["name"] if 0 <= ha_idx < len(hostapis) else ""
                    devices.append(
                        {
                            "index": int(idx),
                            "name": str(d.get("name", f"Device {idx}")).replace("\r", " ").replace("\n", " "),
                            "hostapi": ha_name,
                            "sample_rate": int(d.get("default_samplerate", 16000)),
                            "is_default": (default_in == idx),
                        }
                    )
            except Exception:  # noqa: BLE001
                pass
        return {
            "default_index": default_in,
            "selected_index": self.selected_device,
            "devices": devices,
        }

    def set_device(self, device_index: int | None) -> dict[str, Any]:
        self.selected_device = int(device_index) if device_index is not None else None
        self._save_config()
        return self.list_devices()

    def get_state(self) -> dict[str, Any]:
        loaded = (
            bool(self.ml_worker.get_state().get("whisper_loaded"))
            if self.ml_worker is not None
            else (self._model is not None)
        )
        with self._lock:
            return {
                "available": SD_AVAILABLE and WHISPER_AVAILABLE,
                "sounddevice": SD_AVAILABLE,
                "whisper": WHISPER_AVAILABLE,
                "model": self.model_name,
                "model_loaded": loaded,
                "model_error": self._model_error,
                "status": self.status,
                "device_index": self.selected_device,
            }

    def start_listen(self) -> dict[str, Any]:
        """Start recording; if already listening, stop early and transcribe now."""
        if not (SD_AVAILABLE and WHISPER_AVAILABLE):
            return {"ok": False, "status": "unavailable", "error": "sounddevice or faster-whisper missing"}

        with self._lock:
            if self.status == "listening":
                self._stop_flag.set()
                return {"ok": True, "status": "stopping"}
            if self.status == "transcribing":
                return {"ok": True, "status": "transcribing"}
            self.status = "listening"
            self._stop_flag.clear()
            self._cancel_flag.clear()

        self._worker = threading.Thread(target=self._record_and_transcribe, name="voice-listen", daemon=True)
        self._worker.start()
        return {"ok": True, "status": "listening"}

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self.status == "listening":
                self._cancel_flag.set()
                self._stop_flag.set()
        return {"ok": True}

    def transcribe_array(self, wav_16k: np.ndarray, fallback_text: str = "") -> dict[str, Any]:
        """Transcribe a pre-recorded 16kHz float32 slice (for one-breath 'Hey DJ, ...' commands)."""
        with self._lock:
            if self.status != "idle":
                return {"ok": False, "status": self.status}
            self.status = "transcribing"
        threading.Thread(
            target=self._run_transcription,
            args=(wav_16k, 0.0, True, fallback_text),
            name="voice-transcribe",
            daemon=True,
        ).start()
        return {"ok": True, "status": "transcribing"}

    def _run_transcription(
        self,
        wav: np.ndarray,
        baseline_rms: float = 0.0,
        speech_started: bool = True,
        fallback_text: str = "",
    ) -> None:
        raw_peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        overall_rms = float(np.sqrt(np.mean(np.square(wav)))) if wav.size else 0.0
        if raw_peak > 1e-4:
            gain = min(25.0, 0.85 / raw_peak)
            wav_norm = np.clip(wav * gain, -1.0, 1.0).astype(np.float32)
        else:
            wav_norm = wav.astype(np.float32)

        self._emit({"status": "transcribing"})

        try:
            if self.ml_worker is not None:
                text = self.ml_worker.transcribe(
                    wav_norm,
                    model_name=self.model_name,
                    cache_dir=self.cache_dir,
                    initial_prompt=INITIAL_PROMPT,
                ).strip()
            else:
                model = self._ensure_model()
                segments, _info = model.transcribe(
                    wav_norm,
                    language="en",
                    beam_size=2,
                    vad_filter=False,
                    no_speech_threshold=0.8,
                    condition_on_previous_text=False,
                    initial_prompt=INITIAL_PROMPT,
                )
                seg_texts = [seg.text.strip() for seg in segments if seg.text.strip()]
                text = " ".join(seg_texts).strip()
            if not any(ch.isalnum() for ch in text):
                text = ""
        except Exception as exc:  # noqa: BLE001
            self._set_idle()
            self._emit({"status": "idle", "reason": "error", "error": f"{type(exc).__name__}: {exc}"[:200]})
            return

        if not text and fallback_text:
            text = fallback_text.strip()

        print(
            f"[voice] dur={len(wav)/TARGET_SR:.2f}s raw_peak={raw_peak:.4f} raw_rms={overall_rms:.4f} "
            f"base={baseline_rms:.4f} speech={speech_started} -> {text!r}",
            flush=True,
        )
        self._set_idle()
        if not text:
            self._emit({"status": "idle", "reason": "no_speech"})
        else:
            self._emit({"status": "transcribed", "text": text, "alt_text": fallback_text})

    def _open_stream(self, audio_q: queue.Queue[np.ndarray]):
        dev = self.selected_device

        def callback(indata: np.ndarray, _frames: int, _time_info: Any, _status: Any) -> None:
            audio_q.put(indata[:, 0].copy())

        try:
            stream = sd.InputStream(
                device=dev,
                samplerate=TARGET_SR,
                channels=1,
                dtype="float32",
                blocksize=1600,  # 100ms chunks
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
                dtype="float32",
                blocksize=max(512, int(native_sr * 0.1)),
                callback=callback,
            )
            stream.start()
            return stream, native_sr

    def _record_and_transcribe(self) -> None:
        audio_q: queue.Queue[np.ndarray] = queue.Queue()
        chunks: list[np.ndarray] = []
        stream = None
        native_sr = TARGET_SR
        speech_started = False
        baseline_samples: list[float] = []
        baseline_rms: float = 0.0025
        start_ts = time.monotonic()
        last_speech_ts = start_ts

        self._emit({"status": "listening", "level": 0.0})

        try:
            stream, native_sr = self._open_stream(audio_q)
            while not self._stop_flag.is_set():
                now = time.monotonic()
                elapsed = now - start_ts
                if elapsed >= 25.0:
                    break
                if not speech_started and elapsed >= 6.0:
                    break
                if speech_started and (now - last_speech_ts) >= 2.6:
                    break

                try:
                    chunk = audio_q.get(timeout=0.12)
                except queue.Empty:
                    continue

                chunks.append(chunk)
                rms = float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0
                # Skip first 2 chunks (~200ms) while music is dipping so baseline reflects quiet room
                if len(chunks) > 2 and len(baseline_samples) < 3 and not speech_started:
                    baseline_samples.append(rms)
                    baseline_rms = max(0.001, min(0.02, float(np.median(baseline_samples))))

                onset_thresh = max(0.0045, baseline_rms * 2.2)
                cont_thresh = max(0.0035, baseline_rms * 1.7)
                thresh = cont_thresh if speech_started else onset_thresh
                if rms >= thresh:
                    speech_started = True
                    last_speech_ts = time.monotonic()

                norm_level = min(1.0, rms * 22.0)
                self._emit({"status": "listening", "level": round(norm_level, 3), "speech": speech_started})
        except Exception as exc:  # noqa: BLE001
            self._set_idle()
            self._emit({"status": "idle", "reason": "error", "error": f"{type(exc).__name__}: {exc}"[:200]})
            return
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass

        if self._cancel_flag.is_set():
            self._set_idle()
            self._emit({"status": "idle", "reason": "cancelled"})
            return

        if not chunks:
            self._set_idle()
            self._emit({"status": "idle", "reason": "no_speech"})
            return

        wav = np.concatenate(chunks).astype(np.float32)
        raw_peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        overall_rms = float(np.sqrt(np.mean(np.square(wav)))) if wav.size else 0.0
        if raw_peak < 0.0012:
            print(
                f"[voice] dur={len(wav)/max(1,native_sr):.2f}s raw_peak={raw_peak:.4f} "
                f"raw_rms={overall_rms:.4f} -> muted/silent",
                flush=True,
            )
            self._set_idle()
            self._emit({"status": "idle", "reason": "no_speech"})
            return

        if native_sr != TARGET_SR:
            g = gcd(int(native_sr), TARGET_SR)
            wav = resample_poly(wav, TARGET_SR // g, int(native_sr) // g).astype(np.float32)

        # Auto-gain normalize quiet/far-field webcam mics before Whisper
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 1e-4:
            gain = min(25.0, 0.85 / peak)
            wav = np.clip(wav * gain, -1.0, 1.0).astype(np.float32)

        with self._lock:
            self.status = "transcribing"
        self._emit({"status": "transcribing"})

        try:
            if self.ml_worker is not None:
                text = self.ml_worker.transcribe(
                    wav,
                    model_name=self.model_name,
                    cache_dir=self.cache_dir,
                    initial_prompt=INITIAL_PROMPT,
                ).strip()
            else:
                model = self._ensure_model()
                segments, _info = model.transcribe(
                    wav,
                    language="en",
                    beam_size=2,
                    vad_filter=False,
                    no_speech_threshold=0.8,
                    condition_on_previous_text=False,
                    initial_prompt=INITIAL_PROMPT,
                )
                seg_texts = [seg.text.strip() for seg in segments if seg.text.strip()]
                text = " ".join(seg_texts).strip()
            if not any(ch.isalnum() for ch in text):
                text = ""
        except Exception as exc:  # noqa: BLE001
            self._set_idle()
            self._emit({"status": "idle", "reason": "error", "error": f"{type(exc).__name__}: {exc}"[:200]})
            return

        print(
            f"[voice] dur={len(wav)/TARGET_SR:.2f}s raw_peak={raw_peak:.4f} raw_rms={overall_rms:.4f} "
            f"base={baseline_rms:.4f} speech={speech_started} -> {text!r}",
            flush=True,
        )

        self._set_idle()
        if not text:
            self._emit({"status": "idle", "reason": "no_speech"})
        else:
            self._emit({"status": "transcribed", "text": text})

    def _set_idle(self) -> None:
        with self._lock:
            self.status = "idle"
