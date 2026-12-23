"""FastAPI backend for Ambiance v0.1."""

from __future__ import annotations

import asyncio
import os
import socket
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from server.ducking import WasapiDuckMonitor
from server.generator import AceStepGenerator
from server.hotkeys import WindowsHotkeyManager
from server.sonic import SonicEngine
from server.voice import LocalVoiceListener
from server.wakeword import WakeWordListener

CONTENT_TYPES = {
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".wma": "audio/x-ms-wma",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
    ".ape": "audio/ape",
    ".wv": "audio/wavpack",
}

REMOTE_HTML_PATH = Path(__file__).parent / "remote.html"


def _get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:  # noqa: BLE001
        return "127.0.0.1"


class ConnectionHub:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    async def broadcast(self, message: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_json(message)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def broadcast_threadsafe(self, message: dict[str, Any]) -> None:
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast(message), self.loop)


hub = ConnectionHub()
sonic = SonicEngine()
duck_monitor = WasapiDuckMonitor(
    on_change=lambda state: hub.broadcast_threadsafe({"type": "duck", "state": state})
)
hotkey_manager = WindowsHotkeyManager(
    on_action=lambda action: hub.broadcast_threadsafe({"type": "hotkey", "action": action}),
    on_capture=lambda info: hub.broadcast_threadsafe({"type": "hotkey_capture", **info}),
)
voice_listener = LocalVoiceListener(
    on_event=lambda ev: hub.broadcast_threadsafe(ev),
)
generator = AceStepGenerator(
    on_event=lambda ev: hub.broadcast_threadsafe(ev),
)


def _wake_paused_reason() -> str | None:
    if voice_listener.status != "idle":
        return "voice"
    if duck_monitor.enabled and duck_monitor.ducked:
        return "ducked"
    return None


def _on_wakeword_triggered(phrase: str, wav_slice: Any = None, trailing_text: str = "") -> None:
    one_breath = wav_slice is not None
    print(f"[wake] triggered: {phrase!r} (one_breath={one_breath}, trailing={trailing_text!r})", flush=True)
    hub.broadcast_threadsafe({"type": "wakeword", "phrase": phrase, "one_breath": one_breath})
    if one_breath:
        voice_listener.transcribe_array(wav_slice, fallback_text=trailing_text)
    else:
        # wake_listener has already closed its own mic stream; start recording immediately (~20ms)
        voice_listener.start_listen()


wake_listener = WakeWordListener(
    get_device=lambda: voice_listener.selected_device,
    is_paused_external=_wake_paused_reason,
    on_trigger=_on_wakeword_triggered,
    on_state=lambda state: hub.broadcast_threadsafe({"type": "wakeword_state", "state": state}),
)
now_playing_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    hub.loop = asyncio.get_running_loop()
    duck_monitor.start()
    hotkey_manager.start()
    voice_listener.preload_async()
    wake_listener.start()
    try:
        yield
    finally:
        wake_listener.stop()
        voice_listener.cancel()
        hotkey_manager.stop()
        duck_monitor.stop()


app = FastAPI(title="NeedleDrop Backend", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CommandBody(BaseModel):
    text: str = ""
    alt_text: str | None = None


class FeedbackBody(BaseModel):
    track_id: int
    event: str


class ModeBody(BaseModel):
    mode: str


class DuckConfigBody(BaseModel):
    enabled: bool | None = None
    resume_delay_sec: float | None = None
    threshold: float | None = None
    ignore_pids: list[int] | None = None


class RemoteActionBody(BaseModel):
    action: str
    payload: dict[str, Any] = {}


class HotkeyActionBody(BaseModel):
    action: str


class VoiceConfigBody(BaseModel):
    device_index: int | None = None


class WakeConfigBody(BaseModel):
    enabled: bool


class GenerateBody(BaseModel):
    prompt: str
    title: str = "AI Track"
    instrumental: bool = True
    duration_sec: int = 90
    explicit_duration: bool = False
    continuous: bool = True
    after_current: bool = False


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    lan_ip = _get_lan_ip()
    st = sonic.get_status()
    st["ducking"] = duck_monitor.get_state()
    st["hotkeys"] = hotkey_manager.get_state()
    st["voice"] = voice_listener.get_state()
    st["wakeword"] = wake_listener.get_state()
    st["generator"] = generator.check_health()
    st["lan_ip"] = lan_ip
    st["remote_url"] = f"http://{lan_ip}:8787/remote"
    st["now_playing"] = now_playing_state
    return st


def _stream_audio_file(path_str: str, ext: str, request: Request):
    if not os.path.isfile(path_str):
        raise HTTPException(status_code=404, detail="Audio file missing on disk")

    file_size = os.path.getsize(path_str)
    media_type = CONTENT_TYPES.get(ext, "application/octet-stream")
    range_header = request.headers.get("range")

    common_headers = {
        "Accept-Ranges": "bytes",
        "Access-Control-Allow-Origin": "*",
        "Cache-Control": "no-cache",
    }

    if not range_header:
        return FileResponse(path_str, media_type=media_type, headers=common_headers)

    try:
        unit, rng = range_header.strip().split("=", 1)
        if unit.lower() != "bytes":
            raise ValueError("Unsupported range unit")
        start_s, end_s = rng.split("-", 1)
        if start_s == "":
            length = int(end_s)
            start = max(0, file_size - length)
            end = file_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else file_size - 1
        start = max(0, start)
        end = min(file_size - 1, end)
        if start > end or start >= file_size:
            return JSONResponse(
                status_code=416,
                content={"detail": "Range Not Satisfiable"},
                headers={"Content-Range": f"bytes */{file_size}", **common_headers},
            )
    except Exception:  # noqa: BLE001
        return FileResponse(path_str, media_type=media_type, headers=common_headers)

    chunk_len = end - start + 1

    def iter_range():
        remaining = chunk_len
        with open(path_str, "rb") as f:
            f.seek(start)
            while remaining > 0:
                buf = f.read(min(65536, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                yield buf

    headers = {
        **common_headers,
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Content-Length": str(chunk_len),
    }
    return StreamingResponse(iter_range(), status_code=206, media_type=media_type, headers=headers)


@app.get("/api/audio/{track_id}")
def stream_audio(track_id: int, request: Request):
    found = sonic.get_track_path(track_id)
    if not found:
        raise HTTPException(status_code=404, detail="Track not found")
    path_str, ext = found
    return _stream_audio_file(path_str, ext, request)


@app.get("/api/generate/status")
def generate_status() -> dict[str, Any]:
    return generator.check_health()


@app.post("/api/generate")
def generate_track(body: GenerateBody) -> dict[str, Any]:
    return generator.start_generation(
        prompt=body.prompt,
        title=body.title,
        instrumental=body.instrumental,
        duration_sec=body.duration_sec,
        explicit_duration=body.explicit_duration,
        continuous=body.continuous,
        after_current=body.after_current,
    )


@app.post("/api/generate/stop")
def stop_generate() -> dict[str, Any]:
    return generator.stop_radio("user_stop")


@app.get("/api/favorites")
def list_favorites() -> dict[str, Any]:
    return {"tracks": generator.list_favorites()}


@app.get("/api/favorites/{fav_id}/audio")
def stream_favorite(fav_id: str, request: Request):
    found = generator.get_favorite_audio_path(fav_id)
    if not found:
        raise HTTPException(status_code=404, detail="Favorite track not found")
    path_str, ext = found
    return _stream_audio_file(path_str, ext, request)


@app.delete("/api/favorites/{fav_id}")
def delete_favorite(fav_id: str) -> dict[str, Any]:
    return generator.delete_favorite(fav_id)


@app.get("/api/generated/{gen_id}")
def stream_generated(gen_id: str, request: Request):
    found = generator.get_audio_path(gen_id)
    if not found:
        raise HTTPException(status_code=404, detail="Generated track not found")
    path_str, ext = found
    return _stream_audio_file(path_str, ext, request)


@app.post("/api/generated/{gen_id}/keep")
def keep_generated(gen_id: str) -> dict[str, Any]:
    return generator.keep_track(gen_id)


@app.post("/api/generated/{gen_id}/trash")
def trash_generated(gen_id: str) -> dict[str, Any]:
    return generator.trash_track(gen_id)


@app.post("/api/dj/command")
def dj_command(body: CommandBody) -> dict[str, Any]:
    res = sonic.handle_command(body.text, now_playing=now_playing_state, alt_text=body.alt_text)
    action = res.get("control_action")
    plan_intent = (res.get("plan") or {}).get("intent")
    if action == "stop_generate" or plan_intent in {"play", "bridge"}:
        generator.stop_radio("switched_to_library")
    return res


@app.get("/api/dj/queue")
def dj_queue(count: int = 15) -> dict[str, Any]:
    return {"tracks": sonic.next_tracks(max(1, min(50, count))), "session_label": sonic.session_label}


@app.post("/api/dj/next")
def dj_next(count: int = 15) -> dict[str, Any]:
    return {"tracks": sonic.next_tracks(max(1, min(50, count))), "session_label": sonic.session_label}


@app.post("/api/dj/feedback")
def dj_feedback(body: FeedbackBody) -> dict[str, Any]:
    return sonic.record_feedback(body.track_id, body.event)


@app.post("/api/dj/mode")
async def dj_mode(body: ModeBody) -> dict[str, Any]:
    try:
        mode = sonic.set_mode(body.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await hub.broadcast({"type": "mode", "mode": mode})
    return {"mode": mode}


@app.post("/api/now-playing")
async def set_now_playing(track: dict[str, Any]) -> dict[str, Any]:
    global now_playing_state
    now_playing_state = track
    tid = track.get("id")
    if track.get("is_generated") and track.get("gen_id"):
        generator.mark_playing(str(track["gen_id"]))
    elif tid is not None and not track.get("is_generated"):
        try:
            sonic.mark_played(int(tid))
        except (TypeError, ValueError):
            pass
    await hub.broadcast({"type": "now_playing", "track": track})
    return {"ok": True}


@app.get("/api/ducking/state")
def ducking_state() -> dict[str, Any]:
    return duck_monitor.get_state()


@app.post("/api/ducking/config")
async def ducking_config(body: DuckConfigBody) -> dict[str, Any]:
    state = duck_monitor.configure(
        enabled=body.enabled,
        resume_delay_sec=body.resume_delay_sec,
        threshold=body.threshold,
        ignore_pids=body.ignore_pids,
    )
    await hub.broadcast({"type": "duck", "state": state})
    return state


@app.get("/api/hotkeys")
def get_hotkeys() -> dict[str, Any]:
    return hotkey_manager.get_state()


@app.post("/api/hotkeys/capture")
def start_hotkey_capture(body: HotkeyActionBody) -> dict[str, Any]:
    try:
        return hotkey_manager.start_capture(body.action)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/hotkeys/cancel")
def cancel_hotkey_capture() -> dict[str, Any]:
    return hotkey_manager.cancel_capture()


@app.post("/api/hotkeys/clear")
def clear_hotkey(body: HotkeyActionBody) -> dict[str, Any]:
    try:
        state = hotkey_manager.clear_binding(body.action)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    hub.broadcast_threadsafe({"type": "hotkey_capture", "status": "cleared", "action": body.action, "bindings": state["bindings"]})
    return state


@app.get("/api/voice/status")
def voice_status() -> dict[str, Any]:
    return voice_listener.get_state()


@app.get("/api/voice/devices")
def voice_devices() -> dict[str, Any]:
    return voice_listener.list_devices()


@app.post("/api/voice/config")
def voice_config(body: VoiceConfigBody) -> dict[str, Any]:
    return voice_listener.set_device(body.device_index)


@app.post("/api/voice/listen")
def voice_listen() -> dict[str, Any]:
    # Release wake-word mic stream first so PortAudio never collides on Windows
    wake_listener.pause_and_release(hold_sec=0.8, wait_timeout=0.5)
    return voice_listener.start_listen()


@app.post("/api/voice/cancel")
def voice_cancel() -> dict[str, Any]:
    return voice_listener.cancel()


@app.get("/api/wakeword/state")
def wakeword_state() -> dict[str, Any]:
    return wake_listener.get_state()


@app.post("/api/wakeword/config")
def wakeword_config(body: WakeConfigBody) -> dict[str, Any]:
    return wake_listener.set_enabled(body.enabled)


@app.get("/remote", response_class=HTMLResponse)
def remote_page() -> HTMLResponse:
    return HTMLResponse(REMOTE_HTML_PATH.read_text(encoding="utf-8"))


@app.post("/api/remote/action")
async def remote_action(body: RemoteActionBody) -> dict[str, Any]:
    await hub.broadcast({"type": "remote", "action": body.action, "payload": body.payload})
    return {"ok": True}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    hub.clients.add(ws)
    try:
        await ws.send_json(
            {
                "type": "init",
                "ducking": duck_monitor.get_state(),
                "hotkeys": hotkey_manager.get_state(),
                "voice": voice_listener.get_state(),
                "wakeword": wake_listener.get_state(),
                "generator": generator.check_health(),
                "now_playing": now_playing_state,
                "vibe_mode": sonic.vibe_mode,
            }
        )
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        hub.clients.discard(ws)
    except Exception:  # noqa: BLE001
        hub.clients.discard(ws)
