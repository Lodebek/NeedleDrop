"""ACE-Step 1.5 continuous AI Radio manager with Fast-Start ramp and Keep/Trash staging."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
CONTENT_TYPE_EXT = {
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/mp4": ".m4a",
}

VARIATION_CUES = (
    "",
    ", fresh melodic motif and evolving warm dynamics",
    ", intimate late-night groove with new chord progression",
    ", expressive acoustic solo phrasing and subtle rhythmic shift",
    ", relaxed harmonic variation and spacious room tone",
)


def _slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "ai_track").strip()).strip("_").lower()
    return (s or "ai_track")[:max_len]


def _pick_duration(
    track_num: int,
    explicit_duration: bool,
    requested_duration: int,
    after_current: bool = False,
) -> int:
    if explicit_duration:
        return max(30, min(240, int(requested_duration or 90)))
    # When riffing behind a playing track, we have plenty of time — start right at 90s!
    if after_current:
        return 90 if track_num <= 1 else 120
    # Fast-Start opener ramp so Track #1 starts quickly, then Track #2+ finishes while prior plays
    if track_num <= 1:
        return 45
    if track_num == 2:
        return 90
    return 120


class AceStepGenerator:
    """Continuous AI Radio worker wrapping local ACE-Step 1.5 API server (127.0.0.1:8001)."""

    def __init__(
        self,
        base_url: str | None = None,
        staging_dir: str = "data/generated",
        favorites_dir: str = "data/favorites",
        acestep_dir: str | None = None,
        idle_shutdown_sec: float | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("NEEDLEDROP_ACESTEP_URL")
            or os.environ.get("AMBIANCE_ACESTEP_URL", "http://127.0.0.1:8001")
        ).rstrip("/")
        self.staging_dir = Path(staging_dir)
        self.favorites_dir = Path(favorites_dir)
        self.acestep_dir = Path(
            acestep_dir or os.environ.get("NEEDLEDROP_ACESTEP_DIR", "upstream/ACE-Step-1.5")
        )
        if idle_shutdown_sec is None:
            env_idle = os.environ.get("NEEDLEDROP_ACESTEP_IDLE_SEC")
            idle_shutdown_sec = float(env_idle) if env_idle is not None else 600.0
        self.idle_shutdown_sec = max(0.0, float(idle_shutdown_sec))
        self.on_event = on_event

        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._epoch: int = 0
        self._radio: dict[str, Any] | None = None
        self._gpu_busy: bool = False
        self._active_job: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._tracks: dict[str, tuple[str, str, dict[str, Any]]] = {}  # gen_id -> (path, ext, meta)
        self._recent_staged: list[str] = []
        self._health_cache: tuple[float, bool, str | None] = (0.0, False, None)
        self._proc: subprocess.Popen[bytes] | None = None
        self._managed_pid: int | None = None
        self._log_fh: Any = None
        self._starting_server: bool = False
        self._last_activity_ts: float = time.monotonic()

        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.favorites_dir.mkdir(parents=True, exist_ok=True)

        self._worker = threading.Thread(target=self._worker_loop, name="acestep-radio", daemon=True)
        self._worker.start()

    def _emit(self, payload: dict[str, Any]) -> None:
        if self.on_event:
            try:
                self.on_event(payload)
            except Exception:  # noqa: BLE001
                pass

    def _probe_health(self, timeout: float = 1.5) -> tuple[bool, str | None]:
        url = f"{self.base_url}/health"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    return True, None
                return False, f"HTTP {resp.status}"
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"

    def _acestep_python(self) -> Path:
        if os.name == "nt":
            return self.acestep_dir / ".venv" / "Scripts" / "python.exe"
        return self.acestep_dir / ".venv" / "bin" / "python"

    def _can_autostart(self) -> bool:
        return self._acestep_python().is_file()

    def _managed_alive(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _start_server_process(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            py = self._acestep_python()
            if not py.is_file():
                raise RuntimeError(f"ACE-Step Python not found at {py}")
            log_path = self.staging_dir.parent / "acestep_sidecar.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if self._log_fh is not None:
                try:
                    self._log_fh.close()
                except Exception:  # noqa: BLE001
                    pass
            log_fh = open(log_path, "wb")
            parsed = urllib.parse.urlparse(self.base_url)
            host = parsed.hostname or "127.0.0.1"
            port = str(parsed.port or 8001)
            cmd = [
                str(py.resolve()),
                "-m",
                "uvicorn",
                "acestep.api_server:app",
                "--host",
                host,
                "--port",
                port,
                "--workers",
                "1",
            ]
            kwargs: dict[str, Any] = {
                "cwd": str(self.acestep_dir.resolve()),
                "stdin": subprocess.DEVNULL,
                "stdout": log_fh,
                "stderr": subprocess.STDOUT,
            }
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            try:
                proc = subprocess.Popen(cmd, **kwargs)
            except Exception:
                log_fh.close()
                raise
            self._proc = proc
            self._managed_pid = proc.pid
            self._log_fh = log_fh
            self._starting_server = True
            self._last_activity_ts = time.monotonic()
            print(f"[gen] Auto-starting ACE-Step sidecar (PID {proc.pid}) on {self.base_url}...", flush=True)

    def _stop_server_process(self, reason: str = "idle_timeout") -> bool:
        with self._lock:
            proc = self._proc
            pid = self._managed_pid
            log_fh = self._log_fh
            self._proc = None
            self._managed_pid = None
            self._log_fh = None
            self._starting_server = False
            self._health_cache = (time.monotonic(), False, "asleep")
        if proc is None:
            if log_fh is not None:
                try:
                    log_fh.close()
                except Exception:  # noqa: BLE001
                    pass
            return False
        try:
            if proc.poll() is None:
                if os.name == "nt" and pid is not None:
                    subprocess.run(
                        ["taskkill", "/PID", str(pid), "/T", "/F"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10.0,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                    )
                else:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
        finally:
            if log_fh is not None:
                try:
                    log_fh.close()
                except Exception:  # noqa: BLE001
                    pass
        print(f"[gen] Stopped ACE-Step sidecar (PID {pid}, reason={reason}) to reclaim RAM/commit", flush=True)
        self._emit({"type": "generate", "status": "server_stopped", "reason": reason})
        return True

    def _ensure_server_ready(self, job_epoch: int, client_id: str = "desktop", timeout: float = 90.0) -> None:
        ok, _ = self._probe_health(timeout=1.5)
        if ok:
            with self._lock:
                self._starting_server = False
                self._health_cache = (time.monotonic(), True, None)
            return
        if not self._can_autostart():
            raise RuntimeError("ACE-Step 1.5 server on :8001 is not running")
        self._start_server_process()
        self._emit(
            {
                "type": "generate",
                "status": "generating",
                "client_id": client_id,
                "epoch": job_epoch,
                "elapsed_sec": 0,
                "title": "Waking ACE-Step...",
            }
        )
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                if self._stop_event.is_set():
                    raise RuntimeError("Backend shutting down")
                with self._lock:
                    if self._epoch != job_epoch:
                        return
                    dead = self._proc is not None and self._proc.poll() is not None
                if dead:
                    raise RuntimeError("ACE-Step sidecar exited during startup (see data/acestep_sidecar.log)")
                ok, _ = self._probe_health(timeout=1.5)
                if ok:
                    with self._lock:
                        self._starting_server = False
                        self._health_cache = (time.monotonic(), True, None)
                    print(f"[gen] ACE-Step sidecar is ready on {self.base_url}", flush=True)
                    return
                time.sleep(1.5)
            raise TimeoutError(f"ACE-Step sidecar did not become healthy within {timeout:.0f}s")
        finally:
            with self._lock:
                if self._starting_server:
                    self._starting_server = False

    def sleep_server(self, reason: str = "manual") -> dict[str, Any]:
        self.stop_radio(reason=reason)
        stopped = self._stop_server_process(reason=reason)
        return {"ok": True, "stopped": stopped, "reason": reason}

    def shutdown(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        self._stop_server_process(reason="shutdown")

    def get_pending_tracks(self, client_id: str | None = None) -> list[dict[str, Any]]:
        """Return ready, unplayed generated tracks for the active station (optionally scoped by client_id)."""
        with self._lock:
            if self._radio is None:
                return []
            if client_id is not None and (self._radio.get("client_id") or "desktop") != client_id:
                return []
            return [
                dict(self._tracks[gid][2])
                for gid in self._radio["unplayed_ids"]
                if gid in self._tracks
            ]

    def check_health(self, client_id: str | None = None) -> dict[str, Any]:
        now = time.monotonic()
        can_auto = self._can_autostart()
        managed_alive = self._managed_alive()
        with self._lock:
            c_ts, c_ok, c_err = self._health_cache
            radio_active = self._radio is not None
        asleep_idle = can_auto and not managed_alive and not radio_active and not c_ok
        cache_ttl = 60.0 if asleep_idle else 8.0
        if c_ts == 0.0 or (now - c_ts) >= cache_ttl:
            parsed = urllib.parse.urlparse(self.base_url)
            probe_timeout = 0.25 if (parsed.hostname or "") in {"127.0.0.1", "localhost"} else 1.5
            ok, err = self._probe_health(timeout=probe_timeout)
            with self._lock:
                self._health_cache = (now, ok, err)
        else:
            ok, err = c_ok, c_err
        with self._lock:
            radio_owner = self._radio.get("client_id") if self._radio else None
            radio_matches = (
                (self._radio is not None)
                if client_id is None
                else (self._radio is not None and (radio_owner or "desktop") == client_id)
            )
            pending = (
                [
                    dict(self._tracks[gid][2])
                    for gid in self._radio["unplayed_ids"]
                    if gid in self._tracks
                ]
                if (radio_matches and self._radio is not None)
                else []
            )
            reported_err = self._last_error if (ok or can_auto) else (self._last_error or err)
            return {
                "available": bool(ok or can_auto),
                "running": ok,
                "starting": self._starting_server,
                "can_autostart": can_auto,
                "idle_shutdown_sec": self.idle_shutdown_sec,
                "url": self.base_url,
                "busy": self._gpu_busy,
                "radio_active": radio_matches,
                "radio_client_id": radio_owner,
                "radio_title": self._radio["title"] if (radio_matches and self._radio is not None) else None,
                "radio_epoch": self._epoch,
                "buffered_ahead": len(self._radio["unplayed_ids"]) if (radio_matches and self._radio is not None) else 0,
                "active_job": dict(self._active_job) if (self._active_job and radio_matches) else None,
                "pending_tracks": pending,
                "last_error": reported_err,
            }

    def _post_json(self, path: str, body: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def start_generation(
        self,
        prompt: str,
        title: str = "AI Track",
        instrumental: bool = True,
        duration_sec: int = 90,
        explicit_duration: bool = False,
        continuous: bool = True,
        after_current: bool = False,
        client_id: str = "desktop",
    ) -> dict[str, Any]:
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return {"ok": False, "error": "Empty generation prompt."}
        clean_title = (title or "AI Track").strip() or "AI Track"
        clean_client = (client_id or "desktop").strip() or "desktop"
        dur = max(30, min(240, int(duration_sec or 90)))

        ok, err = self._probe_health(timeout=1.5)
        with self._lock:
            self._health_cache = (time.monotonic(), ok, err)
        if not ok and not self._can_autostart():
            msg = "ACE-Step 1.5 server on :8001 is not running"
            with self._lock:
                self._last_error = f"{msg} ({err})" if err else msg
            self._emit({"type": "generate", "status": "error", "client_id": clean_client, "title": clean_title, "error": msg})
            return {"ok": False, "error": msg}

        with self._lock:
            self._epoch += 1
            epoch = self._epoch
            waiting_gpu = self._gpu_busy
            self._last_error = None
            self._last_activity_ts = time.monotonic()
            self._radio = {
                "epoch": epoch,
                "client_id": clean_client,
                "title": clean_title,
                "base_prompt": clean_prompt,
                "instrumental": bool(instrumental),
                "explicit_duration": bool(explicit_duration),
                "requested_duration": dur,
                "continuous": bool(continuous),
                "after_current": bool(after_current),
                "generated_count": 0,
                "unplayed_ids": [],
            }
            self._wake_event.set()

        print(
            f"[gen] Station started epoch={epoch} client={clean_client} title={clean_title!r} continuous={continuous} "
            f"after_current={after_current} explicit_dur={explicit_duration} waiting_gpu={waiting_gpu}",
            flush=True,
        )
        self._emit(
            {
                "type": "generate",
                "status": "station_started",
                "client_id": clean_client,
                "epoch": epoch,
                "title": clean_title,
                "waiting_gpu": waiting_gpu,
                "continuous": bool(continuous),
                "after_current": bool(after_current),
            }
        )
        return {
            "ok": True,
            "epoch": epoch,
            "client_id": clean_client,
            "title": clean_title,
            "status": "generating",
            "continuous": bool(continuous),
            "after_current": bool(after_current),
            "waiting_gpu": waiting_gpu,
        }

    def stop_radio(self, reason: str = "stopped", client_id: str | None = None) -> dict[str, Any]:
        changed = False
        stopped_client: str | None = None
        with self._lock:
            if self._radio is not None:
                if client_id and self._radio.get("client_id") not in {client_id, None}:
                    return {"ok": True, "radio_active": True, "epoch": self._epoch}
                stopped_client = self._radio.get("client_id") or client_id
                self._epoch += 1
                self._radio = None
                changed = True
            epoch = self._epoch
            self._wake_event.set()
        if changed:
            print(f"[gen] Station stopped epoch={epoch} client={stopped_client} reason={reason}", flush=True)
            ev: dict[str, Any] = {"type": "generate", "status": "stopped", "epoch": epoch, "reason": reason}
            if stopped_client:
                ev["client_id"] = stopped_client
            self._emit(ev)
        return {"ok": True, "radio_active": False, "epoch": epoch}

    def mark_playing(self, gen_id: str) -> None:
        if not gen_id:
            return
        with self._lock:
            if self._radio and gen_id in self._radio["unplayed_ids"]:
                self._radio["unplayed_ids"].remove(gen_id)
                print(
                    f"[gen] Playback started {gen_id} -> buffered={len(self._radio['unplayed_ids'])}, waking worker",
                    flush=True,
                )
                self._wake_event.set()

    def _prune_staging_locked(self, keep_limit: int = 8) -> None:
        protected = set(self._radio["unplayed_ids"]) if self._radio else set()
        while len(self._recent_staged) > keep_limit:
            oldest = self._recent_staged[0]
            if oldest in protected:
                # Find the oldest non-protected entry instead
                victim = next((gid for gid in self._recent_staged if gid not in protected), None)
                if victim is None:
                    break
                self._recent_staged.remove(victim)
            else:
                victim = self._recent_staged.pop(0)
            for candidate in list(self.staging_dir.glob(f"{victim}.*")):
                try:
                    if candidate.is_file():
                        candidate.unlink()
                except Exception:  # noqa: BLE001
                    pass
            self._tracks.pop(victim, None)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            job_spec: dict[str, Any] | None = None
            with self._lock:
                radio = self._radio
                if radio is not None and len(radio["unplayed_ids"]) < 1:
                    if not radio["continuous"] and radio["generated_count"] >= 1:
                        self._radio = None
                    else:
                        track_num = radio["generated_count"] + 1
                        dur = _pick_duration(
                            track_num,
                            radio["explicit_duration"],
                            radio["requested_duration"],
                            after_current=bool(radio.get("after_current")),
                        )
                        cue = VARIATION_CUES[(track_num - 1) % len(VARIATION_CUES)]
                        gen_prompt = f"{radio['base_prompt']}{cue}".strip()
                        display_title = f"{radio['title']} #{track_num}"
                        gen_id = uuid.uuid4().hex[:12]
                        job_spec = {
                            "gen_id": gen_id,
                            "epoch": radio["epoch"],
                            "client_id": radio.get("client_id") or "desktop",
                            "track_num": track_num,
                            "station_title": radio["title"],
                            "title": display_title,
                            "prompt": gen_prompt,
                            "instrumental": radio["instrumental"],
                            "duration_sec": dur,
                        }
                        self._gpu_busy = True
                        self._active_job = {
                            "job_id": gen_id,
                            "epoch": radio["epoch"],
                            "track_num": track_num,
                            "title": display_title,
                            "prompt": gen_prompt,
                            "instrumental": radio["instrumental"],
                            "duration_sec": dur,
                            "status": "generating",
                            "elapsed_sec": 0.0,
                            "started_at": time.monotonic(),
                        }
                else:
                    self._wake_event.clear()

            if job_spec is None:
                if (
                    self.idle_shutdown_sec > 0
                    and self._managed_alive()
                    and not self._gpu_busy
                    and (time.monotonic() - self._last_activity_ts) >= self.idle_shutdown_sec
                ):
                    self.stop_radio(reason="idle_timeout")
                    self._stop_server_process(reason="idle_timeout")
                self._wake_event.wait(timeout=1.0)
                continue

            self._execute_job(job_spec)

    def _execute_job(self, spec: dict[str, Any]) -> None:
        gen_id = spec["gen_id"]
        job_epoch = spec["epoch"]
        client_id = spec.get("client_id") or "desktop"
        track_num = spec["track_num"]
        title = spec["title"]
        prompt = spec["prompt"]
        instrumental = spec["instrumental"]
        duration_sec = spec["duration_sec"]
        t0 = time.monotonic()

        self._emit(
            {
                "type": "generate",
                "status": "generating",
                "client_id": client_id,
                "job_id": gen_id,
                "epoch": job_epoch,
                "track_num": track_num,
                "title": spec["station_title"],
                "display_title": title,
                "prompt": prompt,
                "duration_sec": duration_sec,
                "elapsed_sec": 0,
            }
        )
        try:
            self._ensure_server_ready(job_epoch, client_id=client_id)
            with self._lock:
                if self._epoch != job_epoch or self._radio is None:
                    return
                self._last_activity_ts = time.monotonic()
            payload = {
                "prompt": prompt,
                "lyrics": "[Instrumental]" if instrumental else "",
                "audio_duration": duration_sec,
                "inference_steps": 8,
                "batch_size": 1,
                "audio_format": "flac",
                "thinking": True,
                "lm_backend": os.environ.get("NEEDLEDROP_ACESTEP_LM_BACKEND") or os.environ.get("AMBIANCE_ACESTEP_LM_BACKEND", "vllm"),
            }
            print(
                f"[gen] Submitting epoch={job_epoch} #{track_num} ({duration_sec}s) {gen_id}: {title!r} | {prompt!r}",
                flush=True,
            )
            rel_resp = self._post_json("/release_task", payload, timeout=60.0)
            rel_data = rel_resp.get("data") or {}
            task_id = rel_data.get("task_id")
            if not task_id:
                raise RuntimeError(f"ACE-Step /release_task returned no task_id: {rel_resp}")

            deadline = t0 + 600.0
            last_hb = t0
            result_item: dict[str, Any] | None = None
            superseded = False

            while time.monotonic() < deadline:
                with self._lock:
                    if self._epoch != job_epoch:
                        superseded = True
                        break
                time.sleep(2.0)
                with self._lock:
                    if self._epoch != job_epoch:
                        superseded = True
                        break
                    elapsed = time.monotonic() - t0
                    if self._active_job and self._active_job.get("job_id") == gen_id:
                        self._active_job["elapsed_sec"] = round(elapsed, 1)

                q_resp = self._post_json("/query_result", {"task_id_list": [task_id]}, timeout=30.0)
                items = q_resp.get("data") or []
                entry = next((it for it in items if it.get("task_id") == task_id), items[0] if items else None)
                if entry is not None:
                    st = int(entry.get("status", 0))
                    if st == 1:
                        raw_res = entry.get("result")
                        parsed_res = json.loads(raw_res) if isinstance(raw_res, str) else raw_res
                        if isinstance(parsed_res, list) and parsed_res:
                            result_item = parsed_res[0]
                            break
                        raise RuntimeError(f"ACE-Step task {task_id} succeeded with empty result: {entry}")
                    if st == 2:
                        raise RuntimeError(f"ACE-Step task {task_id} failed: {entry.get('error') or entry.get('result') or entry}")

                if (time.monotonic() - last_hb) >= 4.0:
                    last_hb = time.monotonic()
                    self._emit(
                        {
                            "type": "generate",
                            "status": "generating",
                            "client_id": client_id,
                            "job_id": gen_id,
                            "epoch": job_epoch,
                            "track_num": track_num,
                            "title": spec["station_title"],
                            "display_title": title,
                            "prompt": prompt,
                            "duration_sec": duration_sec,
                            "elapsed_sec": int(round(elapsed)),
                        }
                    )

            if superseded:
                print(f"[gen] Discarded superseded job {gen_id} (epoch={job_epoch})", flush=True)
                return

            if result_item is None:
                raise TimeoutError("ACE-Step generation timed out after 600s")

            file_url = result_item.get("file") or ""
            if not file_url:
                raise RuntimeError(f"ACE-Step result missing audio file URL: {result_item}")

            download_url = urllib.parse.urljoin(self.base_url + "/", file_url)
            req = urllib.request.Request(download_url, method="GET")
            with urllib.request.urlopen(req, timeout=120.0) as resp:
                ctype = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                audio_bytes = resp.read()

            if not audio_bytes:
                raise RuntimeError("Downloaded generated audio was empty")

            # Re-check epoch after download so stale tracks are never saved or emitted
            with self._lock:
                if self._epoch != job_epoch or self._radio is None:
                    print(f"[gen] Discarded stale track after download {gen_id} (epoch={job_epoch})", flush=True)
                    return

            ext = CONTENT_TYPE_EXT.get(ctype)
            if not ext:
                parsed_q = urllib.parse.parse_qs(urllib.parse.urlparse(download_url).query)
                path_hint = (parsed_q.get("path") or [urllib.parse.urlparse(download_url).path])[0]
                suf = Path(path_hint).suffix.lower()
                ext = suf if suf in {".flac", ".mp3", ".wav", ".ogg", ".opus", ".m4a"} else ".flac"

            self.staging_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.staging_dir / f"{gen_id}{ext}"
            out_path.write_bytes(audio_bytes)

            metas = result_item.get("metas") or {}
            elapsed = time.monotonic() - t0
            track = {
                "id": f"gen_{gen_id}",
                "gen_id": gen_id,
                "epoch": job_epoch,
                "is_generated": True,
                "stream_url": f"/api/generated/{gen_id}",
                "artist": "NeedleDrop AI (ACE-Step 1.5)",
                "title": title,
                "album": f"AI Radio — {spec['station_title']}",
                "year": datetime.now().year,
                "ext": ext,
                "bitrate": 0,
                "duration_sec": float(metas.get("duration") or duration_sec),
                "bpm": metas.get("bpm"),
                "keyscale": metas.get("keyscale"),
                "prompt": prompt,
                "reason": f"AI Gen ({elapsed:.0f}s)",
                "score": None,
            }
            meta_path = self.staging_dir / f"{gen_id}.json"
            meta_path.write_text(json.dumps(track, indent=2), encoding="utf-8")

            after_cur_flag = False
            with self._lock:
                if self._epoch != job_epoch or self._radio is None:
                    return
                after_cur_flag = bool(track_num == 1 and self._radio.get("after_current"))
                auto_play = bool(track_num == 1 and not after_cur_flag)
                self._tracks[gen_id] = (str(out_path.resolve()), ext, track)
                self._recent_staged.append(gen_id)
                self._radio["generated_count"] = track_num
                self._radio["unplayed_ids"].append(gen_id)
                self._prune_staging_locked(keep_limit=8)

            print(
                f"[gen] Ready epoch={job_epoch} #{track_num} ({duration_sec}s) in {elapsed:.1f}s "
                f"-> {out_path} ({len(audio_bytes)} bytes, auto_play={auto_play}, after_current={after_cur_flag})",
                flush=True,
            )
            self._emit(
                {
                    "type": "generate",
                    "status": "ready",
                    "client_id": client_id,
                    "job_id": gen_id,
                    "epoch": job_epoch,
                    "track_num": track_num,
                    "auto_play": auto_play,
                    "after_current": after_cur_flag,
                    "title": title,
                    "elapsed_sec": round(elapsed, 1),
                    "track": track,
                }
            )
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"[gen] Error {gen_id}: {err_msg}", flush=True)
            with self._lock:
                if self._epoch == job_epoch:
                    self._last_error = err_msg
                    # Pause radio briefly on hard error so we don't spam failing jobs
                    self._radio = None
            self._emit(
                {
                    "type": "generate",
                    "status": "error",
                    "client_id": client_id,
                    "job_id": gen_id,
                    "epoch": job_epoch,
                    "title": title,
                    "error": err_msg[:300],
                }
            )
        finally:
            with self._lock:
                self._gpu_busy = False
                self._active_job = None
                self._last_activity_ts = time.monotonic()

    def get_audio_path(self, gen_id: str) -> tuple[str, str] | None:
        if not SAFE_ID_RE.match(gen_id or ""):
            return None
        with self._lock:
            hit = self._tracks.get(gen_id)
            if hit and os.path.isfile(hit[0]):
                return hit[0], hit[1]
        for candidate in self.staging_dir.glob(f"{gen_id}.*"):
            suf = candidate.suffix.lower()
            if suf != ".json" and candidate.is_file():
                return str(candidate.resolve()), suf
        return None

    def keep_track(self, gen_id: str) -> dict[str, Any]:
        if not SAFE_ID_RE.match(gen_id or ""):
            return {"ok": False, "error": "Invalid gen_id"}
        found = self.get_audio_path(gen_id)
        if not found:
            return {"ok": False, "error": "Generated track not found"}
        src_audio, ext = found
        meta_src = self.staging_dir / f"{gen_id}.json"
        title = gen_id
        if meta_src.is_file():
            try:
                title = json.loads(meta_src.read_text(encoding="utf-8")).get("title") or gen_id
            except Exception:  # noqa: BLE001
                pass

        self.favorites_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = _slugify(title)
        dst_audio = self.favorites_dir / f"{stamp}_{slug}{ext}"
        shutil.copy2(src_audio, dst_audio)
        if meta_src.is_file():
            dst_meta = self.favorites_dir / f"{stamp}_{slug}.json"
            shutil.copy2(meta_src, dst_meta)
        return {"ok": True, "gen_id": gen_id, "saved_path": str(dst_audio.resolve())}

    def trash_track(self, gen_id: str) -> dict[str, Any]:
        if not SAFE_ID_RE.match(gen_id or ""):
            return {"ok": False, "error": "Invalid gen_id"}
        removed: list[str] = []
        for candidate in list(self.staging_dir.glob(f"{gen_id}.*")):
            try:
                if candidate.is_file():
                    candidate.unlink()
                    removed.append(candidate.name)
            except Exception:  # noqa: BLE001
                pass
        with self._lock:
            self._tracks.pop(gen_id, None)
            if gen_id in self._recent_staged:
                self._recent_staged.remove(gen_id)
            if self._radio and gen_id in self._radio["unplayed_ids"]:
                self._radio["unplayed_ids"].remove(gen_id)
            if self._radio is not None:
                self._wake_event.set()
        return {"ok": True, "gen_id": gen_id, "removed": removed}

    def list_favorites(self) -> list[dict[str, Any]]:
        """List saved AI favorite tracks from data/favorites/ (newest first)."""
        if not self.favorites_dir.is_dir():
            return []
        audio_exts = {".flac", ".mp3", ".wav", ".ogg", ".opus", ".m4a"}
        items: list[tuple[float, dict[str, Any]]] = []
        for entry in self.favorites_dir.iterdir():
            if not entry.is_file() or entry.suffix.lower() not in audio_exts:
                continue
            stem = entry.stem
            if not SAFE_ID_RE.match(stem):
                continue
            meta: dict[str, Any] = {}
            meta_file = entry.with_suffix(".json")
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    meta = {}
            st = entry.stat()
            track = {
                "id": f"fav_{stem}",
                "fav_id": stem,
                "is_generated": True,
                "is_favorite": True,
                "stream_url": f"/api/favorites/{stem}/audio",
                "artist": meta.get("artist") or "NeedleDrop AI (ACE-Step 1.5)",
                "title": meta.get("title") or stem,
                "album": meta.get("album") or "AI Favorites",
                "year": meta.get("year") or datetime.fromtimestamp(st.st_mtime).year,
                "ext": entry.suffix.lower(),
                "bitrate": int(meta.get("bitrate") or 0),
                "duration_sec": float(meta.get("duration_sec") or 0.0),
                "bpm": meta.get("bpm"),
                "keyscale": meta.get("keyscale"),
                "prompt": meta.get("prompt") or "",
                "reason": "★ Saved AI",
                "score": None,
            }
            items.append((st.st_mtime, track))
        items.sort(key=lambda pair: -pair[0])
        return [track for _, track in items]

    def get_favorite_audio_path(self, fav_id: str) -> tuple[str, str] | None:
        if not SAFE_ID_RE.match(fav_id or ""):
            return None
        audio_exts = {".flac", ".mp3", ".wav", ".ogg", ".opus", ".m4a"}
        for candidate in self.favorites_dir.glob(f"{fav_id}.*"):
            suf = candidate.suffix.lower()
            if suf in audio_exts and candidate.is_file():
                return str(candidate.resolve()), suf
        return None

    def delete_favorite(self, fav_id: str) -> dict[str, Any]:
        if not SAFE_ID_RE.match(fav_id or ""):
            return {"ok": False, "error": "Invalid fav_id"}
        removed: list[str] = []
        for candidate in list(self.favorites_dir.glob(f"{fav_id}.*")):
            try:
                if candidate.is_file():
                    candidate.unlink()
                    removed.append(candidate.name)
            except Exception:  # noqa: BLE001
                pass
        return {"ok": True, "fav_id": fav_id, "removed": removed}
