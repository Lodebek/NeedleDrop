"""Idle-reaped subprocess worker for heavy CPU ML models (faster-whisper + CLAP text encoding).

On Windows, loading ctranslate2/onnxruntime or torch inside the main FastAPI process permanently
commits ~2.3-2.4 GB each even after Python objects are deleted. Running them in a dedicated
subprocess that exits after an idle timeout returns 100% of that commit charge to the OS.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np

DEFAULT_ML_IDLE_SEC = 300.0


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    return env


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def _extract_feature_tensor(out: Any):
    import torch

    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    return out[0]


def _worker_main() -> None:
    # Reserve real stdout strictly for JSON-line responses; redirect prints/progress to stderr.
    proto_out = sys.stdout
    sys.stdout = sys.stderr

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    whisper_model: Any = None
    whisper_key: tuple[str, str] | None = None
    clap_processor: Any = None
    clap_model: Any = None
    clap_key: tuple[str, str] | None = None

    def send(obj: dict[str, Any]) -> None:
        proto_out.write(json.dumps(obj) + "\n")
        proto_out.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:  # noqa: BLE001
            send({"ok": False, "error": f"bad json: {exc}"})
            continue

        op = req.get("op")
        if op == "quit":
            send({"ok": True})
            return

        if op == "transcribe":
            try:
                model_name = str(req.get("model") or "small.en")
                cache_dir = str(req.get("cache_dir") or "data/hf_cache")
                initial_prompt = str(req.get("initial_prompt") or "")
                raw_bytes = base64.b64decode(req.get("audio_b64") or "")
                wav = np.frombuffer(raw_bytes, dtype=np.float32)

                key = (model_name, cache_dir)
                if whisper_model is None or whisper_key != key:
                    from faster_whisper import WhisperModel

                    whisper_model = WhisperModel(
                        model_name,
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=2,
                        download_root=cache_dir,
                        local_files_only=True,
                    )
                    whisper_key = key

                segments, _info = whisper_model.transcribe(
                    wav,
                    language="en",
                    beam_size=2,
                    vad_filter=False,
                    no_speech_threshold=0.8,
                    condition_on_previous_text=False,
                    initial_prompt=initial_prompt or None,
                )
                seg_texts = [seg.text.strip() for seg in segments if seg.text.strip()]
                text = " ".join(seg_texts).strip()
                if not any(ch.isalnum() for ch in text):
                    text = ""
                send({"ok": True, "text": text})
            except Exception as exc:  # noqa: BLE001
                send({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]})
            continue

        if op == "clap_text":
            try:
                model_id = str(req.get("model_id") or "laion/larger_clap_music")
                cache_dir = str(req.get("cache_dir") or "data/hf_cache")
                text = str(req.get("text") or "")

                import torch

                key = (model_id, cache_dir)
                if clap_model is None or clap_processor is None or clap_key != key:
                    from transformers import ClapModel, ClapProcessor

                    clap_processor = ClapProcessor.from_pretrained(
                        model_id, cache_dir=cache_dir, local_files_only=True
                    )
                    clap_model = ClapModel.from_pretrained(
                        model_id, cache_dir=cache_dir, local_files_only=True
                    )
                    clap_model.eval()
                    clap_model.to("cpu")
                    clap_key = key

                inputs = clap_processor(text=[text], padding=True, return_tensors="pt")
                with torch.no_grad():
                    feats = _extract_feature_tensor(clap_model.get_text_features(**inputs))
                vec = _norm(feats[0].float().cpu().numpy())
                send({"ok": True, "vec": vec.tolist()})
            except Exception as exc:  # noqa: BLE001
                send({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]})
            continue

        send({"ok": False, "error": f"unknown op: {op!r}"})


class MLWorkerClient:
    """Manages a lazy, idle-reaped subprocess hosting faster-whisper and CLAP CPU text encoding."""

    def __init__(self, idle_sec: float | None = None) -> None:
        if idle_sec is None:
            env_val = os.environ.get("NEEDLEDROP_ML_IDLE_SEC")
            idle_sec = float(env_val) if env_val is not None else DEFAULT_ML_IDLE_SEC
        self.idle_sec = max(0.0, float(idle_sec))

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._last_used: float = 0.0
        self.whisper_loaded: bool = False
        self.clap_loaded: bool = False
        self.last_error: str | None = None

        self._reaper: threading.Thread | None = None
        if self.idle_sec > 0:
            self._reaper = threading.Thread(target=self._reap_loop, name="ml-worker-reaper", daemon=True)
            self._reaper.start()

    def _is_alive_locked(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _spawn_locked(self) -> subprocess.Popen[str]:
        if self._is_alive_locked():
            assert self._proc is not None
            return self._proc
        kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "bufsize": 1,
            "env": _worker_env(),
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        proc = subprocess.Popen([sys.executable, "-u", "-m", "server.ml_worker"], **kwargs)
        self._proc = proc
        self._last_used = time.monotonic()
        self.whisper_loaded = False
        self.clap_loaded = False
        self.last_error = None
        return proc

    def _stop_proc_locked(self, reason: str = "shutdown") -> None:
        proc = self._proc
        self._proc = None
        self.whisper_loaded = False
        self.clap_loaded = False
        if proc is None:
            return
        try:
            if proc.poll() is None:
                if proc.stdin is not None:
                    try:
                        proc.stdin.write('{"op":"quit"}\n')
                        proc.stdin.flush()
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
        finally:
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:  # noqa: BLE001
                        pass
        if reason == "idle":
            print(
                f"[ml-worker] Idle >= {self.idle_sec:.0f}s — unloaded Whisper/CLAP worker to reclaim RAM/commit",
                flush=True,
            )

    def _reap_loop(self) -> None:
        interval = max(0.25, min(15.0, self.idle_sec / 2.0))
        while not self._stop_event.wait(interval):
            if not self._lock.acquire(blocking=False):
                continue
            try:
                if self._is_alive_locked() and (time.monotonic() - self._last_used) >= self.idle_sec:
                    self._stop_proc_locked(reason="idle")
            finally:
                self._lock.release()

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            proc = self._spawn_locked()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                resp_line = proc.stdout.readline()
                if not resp_line:
                    raise RuntimeError("ML worker exited unexpectedly")
                resp = json.loads(resp_line)
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"{type(exc).__name__}: {exc}"[:200]
                self._stop_proc_locked(reason="error")
                raise
            self._last_used = time.monotonic()
            if not resp.get("ok"):
                err = str(resp.get("error") or "unknown worker error")
                self.last_error = err[:200]
                raise RuntimeError(err)
            return resp

    def transcribe(
        self,
        wav_16k: np.ndarray,
        *,
        model_name: str = "small.en",
        cache_dir: str = "data/hf_cache",
        initial_prompt: str = "",
    ) -> str:
        audio_b64 = base64.b64encode(np.asarray(wav_16k, dtype=np.float32).tobytes()).decode("ascii")
        resp = self._request(
            {
                "op": "transcribe",
                "model": model_name,
                "cache_dir": cache_dir,
                "audio_b64": audio_b64,
                "initial_prompt": initial_prompt,
            }
        )
        with self._lock:
            self.whisper_loaded = True
            self.last_error = None
        return str(resp.get("text") or "")

    def encode_clap_text(
        self,
        text: str,
        *,
        model_id: str = "laion/larger_clap_music",
        cache_dir: str = "data/hf_cache",
    ) -> np.ndarray:
        resp = self._request(
            {
                "op": "clap_text",
                "model_id": model_id,
                "cache_dir": cache_dir,
                "text": text,
            }
        )
        with self._lock:
            self.clap_loaded = True
            self.last_error = None
        return _norm(np.asarray(resp["vec"], dtype=np.float32))

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            alive = self._is_alive_locked()
            idle_for = (time.monotonic() - self._last_used) if alive and self._last_used > 0 else None
            return {
                "running": alive,
                "pid": self._proc.pid if alive and self._proc is not None else None,
                "whisper_loaded": self.whisper_loaded if alive else False,
                "clap_loaded": self.clap_loaded if alive else False,
                "idle_sec": self.idle_sec,
                "idle_for_sec": round(idle_for, 1) if idle_for is not None else None,
                "last_error": self.last_error,
            }

    def shutdown(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._stop_proc_locked(reason="shutdown")


if __name__ == "__main__":
    _worker_main()
