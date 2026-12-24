"""Windows WASAPI audio-session monitor for automatic gap-filler ducking."""

from __future__ import annotations

import gc
import os
import threading
import time
from typing import Any, Callable

try:
    import comtypes
    import psutil
    from pycaw.pycaw import AudioUtilities, IAudioMeterInformation

    WASAPI_AVAILABLE = True
except Exception:  # noqa: BLE001
    WASAPI_AVAILABLE = False


class WasapiDuckMonitor:
    """Polls active Windows audio sessions and reports when another app is playing sound."""

    def __init__(
        self,
        threshold: float = 0.008,
        trigger_polls: int = 2,
        resume_delay_sec: float = 2.5,
        poll_interval: float = 0.35,
        on_change: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.threshold = threshold
        self.trigger_polls = trigger_polls
        self.resume_delay_sec = resume_delay_sec
        self.poll_interval = poll_interval
        self.on_change = on_change

        self._lock = threading.Lock()
        self.enabled: bool = True
        self.ducked: bool = False
        self.source: str | None = None
        self.peak: float = 0.0
        self.ignore_pids: set[int] = {os.getpid()}
        self.ignore_names: set[str] = {"electron.exe", "ambiance.exe", "needledrop.exe"}

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_streak: int = 0
        self._last_active_ts: float = 0.0
        self._last_error: str | None = None

    def start(self) -> None:
        if not WASAPI_AVAILABLE or self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="wasapi-duck", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "available": WASAPI_AVAILABLE,
                "enabled": self.enabled,
                "ducked": self.ducked,
                "source": self.source,
                "peak": round(self.peak, 4),
                "resume_delay_sec": self.resume_delay_sec,
                "threshold": self.threshold,
                "last_error": self._last_error,
            }

    def configure(
        self,
        *,
        enabled: bool | None = None,
        resume_delay_sec: float | None = None,
        threshold: float | None = None,
        ignore_pids: list[int] | None = None,
    ) -> dict[str, Any]:
        emit_state: dict[str, Any] | None = None
        with self._lock:
            if enabled is not None:
                self.enabled = bool(enabled)
                if not self.enabled and self.ducked:
                    self.ducked = False
                    self.source = None
                    self._active_streak = 0
                    emit_state = {
                        "available": WASAPI_AVAILABLE,
                        "enabled": self.enabled,
                        "ducked": self.ducked,
                        "source": self.source,
                        "peak": round(self.peak, 4),
                        "resume_delay_sec": self.resume_delay_sec,
                        "threshold": self.threshold,
                        "last_error": self._last_error,
                    }
            if resume_delay_sec is not None:
                self.resume_delay_sec = max(0.5, min(15.0, float(resume_delay_sec)))
            if threshold is not None:
                self.threshold = max(0.001, min(0.2, float(threshold)))
            if ignore_pids is not None:
                for pid in ignore_pids:
                    try:
                        p = int(pid)
                        if p > 0:
                            self.ignore_pids.add(p)
                    except (TypeError, ValueError):
                        continue
        if emit_state is not None and self.on_change:
            self.on_change(emit_state)
        return self.get_state()

    def _sample_external_peak(self) -> tuple[float, str | None]:
        with self._lock:
            ignore_pids = set(self.ignore_pids)
            ignore_names = set(self.ignore_names)

        max_peak = 0.0
        max_source: str | None = None

        sessions = AudioUtilities.GetAllSessions()
        for session in sessions:
            try:
                proc = session.Process
                if proc is None:
                    continue
                pid = int(proc.pid)
                if pid in ignore_pids:
                    continue
                try:
                    name = (proc.name() or "").strip()
                except Exception:  # noqa: BLE001
                    name = ""
                if name.lower() in ignore_names:
                    continue
                # Guard against stale PIDs or child Electron renderer processes
                if not name:
                    try:
                        name = psutil.Process(pid).name()
                    except Exception:  # noqa: BLE001
                        name = f"pid:{pid}"
                    if name.lower() in ignore_names:
                        continue

                ctl = getattr(session, "_ctl", None)
                if ctl is None:
                    continue
                meter = ctl.QueryInterface(IAudioMeterInformation)
                val = float(meter.GetPeakValue())
                if val > max_peak:
                    max_peak = val
                    max_source = name
            except Exception:  # noqa: BLE001
                continue

        return max_peak, max_source

    def _run(self) -> None:
        comtypes.CoInitialize()
        polls = 0
        try:
            while not self._stop_event.is_set():
                polls += 1
                if polls % 900 == 0:
                    gc.collect()
                emit_state: dict[str, Any] | None = None
                try:
                    peak, source = self._sample_external_peak()
                    now = time.monotonic()

                    with self._lock:
                        self.peak = peak
                        self._last_error = None
                        if not self.enabled:
                            self._active_streak = 0
                            if self.ducked:
                                self.ducked = False
                                self.source = None
                                emit_state = self._snapshot_unlocked()
                        else:
                            if peak >= self.threshold:
                                self._active_streak += 1
                                self._last_active_ts = now
                                if not self.ducked and self._active_streak >= self.trigger_polls:
                                    self.ducked = True
                                    self.source = source
                                    emit_state = self._snapshot_unlocked()
                                elif self.ducked and source and source != self.source:
                                    self.source = source
                                    emit_state = self._snapshot_unlocked()
                            else:
                                self._active_streak = 0
                                if self.ducked and (now - self._last_active_ts) >= self.resume_delay_sec:
                                    self.ducked = False
                                    self.source = None
                                    emit_state = self._snapshot_unlocked()
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        self._last_error = f"{type(exc).__name__}: {exc}"[:200]

                if emit_state is not None and self.on_change:
                    try:
                        self.on_change(emit_state)
                    except Exception:  # noqa: BLE001
                        pass

                self._stop_event.wait(self.poll_interval)
        finally:
            try:
                comtypes.CoUninitialize()
            except Exception:  # noqa: BLE001
                pass

    def _snapshot_unlocked(self) -> dict[str, Any]:
        return {
            "available": WASAPI_AVAILABLE,
            "enabled": self.enabled,
            "ducked": self.ducked,
            "source": self.source,
            "peak": round(self.peak, 4),
            "resume_delay_sec": self.resume_delay_sec,
            "threshold": self.threshold,
            "last_error": self._last_error,
        }
