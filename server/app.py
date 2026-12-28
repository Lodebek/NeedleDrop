"""FastAPI backend for Ambiance v0.1."""

from __future__ import annotations

import asyncio
import io
import json
import os
import socket
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Cap BLAS/OpenMP thread pools before importing numpy/scipy to avoid ~650 MB idle commit charge on Windows.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import psutil
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel

from server.alexa import AlexaSkillHandler, resolve_alexa_base_url, verify_alexa_request, verify_media_token
from server.auth import SESSION_COOKIE_NAME, AuthManager
from server.ducking import WasapiDuckMonitor
from server.generator import AceStepGenerator
from server.hotkeys import WindowsHotkeyManager
from server.ml_worker import MLWorkerClient
from server.sonic import SonicEngine, _norm_client_id
from server.transcode import ALEXA_PASSTHROUGH_EXTS, get_mobile_audio_path, prefetch_mobile_audio
from server.voice import INITIAL_PROMPT, LocalVoiceListener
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
CAR_HTML_PATH = Path(__file__).parent / "car.html"
SW_JS_PATH = Path(__file__).parent / "sw.js"
ICONS_DIR = Path(__file__).parent / "icons"
PLAYBACK_ISSUES_PATH = Path("data/playback_issues.jsonl")
PUBLIC_PATHS = {
    "/",
    "/car",
    "/car/manifest.json",
    "/sw.js",
    "/icons/icon-192.png",
    "/icons/icon-512.png",
    "/remote",
    "/pair",
    "/api/auth/status",
    "/api/auth/login",
    "/api/auth/logout",
    "/api/auth/pair",
    "/api/auth/pair-code",
}


_lan_ip_cache: tuple[float, str] = (0.0, "127.0.0.1")


def _get_lan_ip() -> str:
    global _lan_ip_cache
    now = time.monotonic()
    c_ts, c_ip = _lan_ip_cache
    if c_ts > 0.0 and (now - c_ts) < 300.0:
        return c_ip
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        _lan_ip_cache = (now, ip)
        return ip
    except Exception:  # noqa: BLE001
        return c_ip


class ConnectionHub:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.client_ids: dict[WebSocket, str] = {}
        self.loop: asyncio.AbstractEventLoop | None = None

    async def broadcast(self, message: dict[str, Any]) -> None:
        target_client = (
            str(message.get("client_id"))
            if message.get("type") in {"generate", "artist_lock", "mode", "now_playing"}
            and message.get("client_id")
            else None
        )
        dead: list[WebSocket] = []
        for ws in list(self.clients):
            if target_client is not None and self.client_ids.get(ws) != target_client:
                continue
            try:
                await ws.send_json(message)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)
            self.client_ids.pop(ws, None)

    def broadcast_threadsafe(self, message: dict[str, Any]) -> None:
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast(message), self.loop)


auth_mgr = AuthManager()
hub = ConnectionHub()
ml_worker = MLWorkerClient()
sonic = SonicEngine(ml_worker=ml_worker)
duck_monitor = WasapiDuckMonitor(
    on_change=lambda state: hub.broadcast_threadsafe({"type": "duck", "state": state})
)
hotkey_manager = WindowsHotkeyManager(
    on_action=lambda action: hub.broadcast_threadsafe({"type": "hotkey", "action": action}),
    on_capture=lambda info: hub.broadcast_threadsafe({"type": "hotkey_capture", **info}),
)
voice_listener = LocalVoiceListener(
    on_event=lambda ev: hub.broadcast_threadsafe(ev),
    ml_worker=ml_worker,
)
generator = AceStepGenerator(
    on_event=lambda ev: hub.broadcast_threadsafe(ev),
)


def _append_playback_issue(rec: dict[str, Any]) -> None:
    if "ts" not in rec:
        rec = {"ts": datetime.now(timezone.utc).isoformat(), **rec}
    try:
        PLAYBACK_ISSUES_PATH.parent.mkdir(parents=True, exist_ok=True)
        with PLAYBACK_ISSUES_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if PLAYBACK_ISSUES_PATH.stat().st_size > 512 * 1024:
            lines = PLAYBACK_ISSUES_PATH.read_text(encoding="utf-8").splitlines()[-400:]
            PLAYBACK_ISSUES_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError:
        pass


alexa_handler = AlexaSkillHandler(
    sonic=sonic,
    generator=generator,
    auth_mgr=auth_mgr,
    log_issue_fn=_append_playback_issue,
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
now_playing_by_client: dict[str, dict[str, Any]] = {}


def _resolve_client_id(request: Request, body_client_id: str | None = None) -> str:
    raw = (
        body_client_id
        or request.headers.get("x-needledrop-client")
        or request.query_params.get("client_id")
        or "desktop"
    )
    return _norm_client_id(raw)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    hub.loop = asyncio.get_running_loop()
    duck_monitor.start()
    hotkey_manager.start()
    wake_listener.start()
    try:
        yield
    finally:
        wake_listener.stop()
        voice_listener.cancel()
        hotkey_manager.stop()
        duck_monitor.stop()
        generator.shutdown()
        ml_worker.shutdown()


app = FastAPI(title="NeedleDrop Backend", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8787", "http://localhost:8787", "null"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def enforce_remote_auth(request: Request, call_next):
    if (
        request.method == "OPTIONS"
        or request.url.path in PUBLIC_PATHS
        or request.url.path.startswith("/alexa/")
    ):
        return await call_next(request)
    client_host = request.client.host if request.client else None
    ok, code, reason = auth_mgr.check_request_auth(request.headers, request.cookies, client_host)
    if not ok:
        return JSONResponse(status_code=code, content={"detail": reason})
    return await call_next(request)


class CommandBody(BaseModel):
    text: str = ""
    alt_text: str | None = None
    now_playing: dict[str, Any] | None = None
    client_id: str | None = None


class LoginBody(BaseModel):
    token: str = ""


class PairBody(BaseModel):
    code: str = ""


class FeedbackBody(BaseModel):
    track_id: int
    event: str
    client_id: str | None = None


class ModeBody(BaseModel):
    mode: str
    client_id: str | None = None


class FilterPlayBody(BaseModel):
    artist: str | None = None
    genre: str | None = None
    year_min: int | None = None
    year_max: int | None = None
    mood: str | None = None
    lock_artist: bool = False
    count: int = 20
    client_id: str | None = None


class FreeformBody(BaseModel):
    client_id: str | None = None
    count: int = 20


class PrefetchItem(BaseModel):
    id: int | str | None = None
    is_generated: bool = False
    gen_id: str | None = None
    is_favorite: bool = False
    fav_id: str | None = None


class PrefetchBody(BaseModel):
    items: list[PrefetchItem] = []
    quality: str = "mobile"


class ClientLogBody(BaseModel):
    event: str
    client_id: str | None = None
    track_id: int | str | None = None
    artist: str | None = None
    title: str | None = None
    ext: str | None = None
    quality: str | None = None
    attempt: int | None = None
    error_code: int | None = None
    ready_state: int | None = None
    network_state: int | None = None
    current_time: float | None = None
    was_prefetched: bool | None = None
    detail: str | None = None


class LockArtistBody(BaseModel):
    artist: str | None = None
    client_id: str | None = None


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
    client_id: str = "desktop"


@app.get("/api/status")
def api_status(request: Request) -> dict[str, Any]:
    cid = _resolve_client_id(request)
    lan_ip = _get_lan_ip()
    st = sonic.get_status(client_id=cid)
    st["ducking"] = duck_monitor.get_state()
    st["hotkeys"] = hotkey_manager.get_state()
    st["voice"] = voice_listener.get_state()
    st["wakeword"] = wake_listener.get_state()
    st["generator"] = generator.check_health(client_id=cid)
    st["ml_worker"] = ml_worker.get_state()
    try:
        mi = psutil.Process(os.getpid()).memory_info()
        st["memory"] = {
            "rss_mb": round(mi.rss / (1024 * 1024), 1),
            "commit_mb": round(getattr(mi, "private", mi.vms) / (1024 * 1024), 1),
        }
    except Exception:  # noqa: BLE001
        st["memory"] = None
    st["lan_ip"] = lan_ip
    st["remote_url"] = f"http://{lan_ip}:8787/remote"
    st["now_playing"] = now_playing_by_client.get(cid, now_playing_state if cid == "desktop" else {})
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
        "Cache-Control": "private, max-age=3600",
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


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/car", status_code=302)


@app.get("/car", response_class=HTMLResponse)
def car_page() -> HTMLResponse:
    return HTMLResponse(CAR_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/car/manifest.json")
def car_manifest() -> dict[str, Any]:
    return {
        "id": "/car",
        "name": "NeedleDrop",
        "short_name": "NeedleDrop",
        "start_url": "/car",
        "scope": "/",
        "display": "standalone",
        "orientation": "portrait",
        "background_color": "#0f1116",
        "theme_color": "#12141a",
        "icons": [
            {
                "src": "/icons/icon-192.png",
                "sizes": "192x192",
                "type": "image/png",
                "purpose": "any maskable",
            },
            {
                "src": "/icons/icon-512.png",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "any maskable",
            },
        ],
    }


@app.get("/sw.js")
def service_worker() -> FileResponse:
    return FileResponse(
        str(SW_JS_PATH),
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
    )


@app.get("/icons/icon-192.png")
def icon_192() -> FileResponse:
    return FileResponse(str(ICONS_DIR / "icon-192.png"), media_type="image/png")


@app.get("/icons/icon-512.png")
def icon_512() -> FileResponse:
    return FileResponse(str(ICONS_DIR / "icon-512.png"), media_type="image/png")


@app.get("/api/auth/status")
def auth_status(request: Request) -> dict[str, Any]:
    client_host = request.client.host if request.client else None
    proxied = auth_mgr.is_proxied(request.headers, client_host)
    ok, _code, _reason = auth_mgr.check_request_auth(request.headers, request.cookies, client_host)
    return {
        "auth_required": proxied,
        "authenticated": ok,
        "identity": auth_mgr.identity_from_headers(request.headers) or None,
    }


@app.post("/api/auth/login")
def auth_login(body: LoginBody, request: Request) -> JSONResponse:
    client_host = request.client.host if request.client else None
    ok_id, reason = auth_mgr.check_identity(request.headers)
    if auth_mgr.is_proxied(request.headers, client_host) and not ok_id:
        return JSONResponse(status_code=403, content={"detail": reason})
    ckey = auth_mgr.client_key(request.headers, client_host)
    if auth_mgr.is_login_rate_limited(ckey):
        return JSONResponse(status_code=429, content={"detail": "Too many failed attempts — wait 60s."})
    if not auth_mgr.verify_token(body.token):
        auth_mgr.record_login_failure(ckey)
        return JSONResponse(status_code=401, content={"detail": "Invalid token."})
    auth_mgr.clear_login_failures(ckey)
    resp = JSONResponse(content={"ok": True})
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=auth_mgr.make_session_cookie(ttl_sec=30 * 86400),
        max_age=30 * 86400,
        httponly=True,
        samesite="lax",
        secure=auth_mgr.is_https(request.headers, request.url.scheme),
        path="/",
    )
    return resp


@app.post("/api/auth/logout")
def auth_logout() -> JSONResponse:
    resp = JSONResponse(content={"ok": True})
    resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return resp


@app.post("/api/auth/pair-code")
def auth_create_pair_code(request: Request) -> JSONResponse:
    client_host = request.client.host if request.client else None
    if auth_mgr.is_proxied(request.headers, client_host):
        return JSONResponse(status_code=403, content={"detail": "Local desktop only."})
    import segno

    code, ttl = auth_mgr.create_pair_code(ttl_sec=900)
    base = auth_mgr.remote_url or f"http://{_get_lan_ip()}:8787"
    pair_url = f"{base}/car#pair={code}"
    svg = segno.make(pair_url, error="m").svg_inline(
        scale=4, border=2, dark="#000000", light="#ffffff"
    )
    return JSONResponse(
        content={
            "ok": True,
            "url": pair_url,
            "display_url": f"{base}/car",
            "expires_in_sec": ttl,
            "svg": svg,
        }
    )


@app.post("/api/auth/pair")
def auth_pair(body: PairBody, request: Request) -> JSONResponse:
    client_host = request.client.host if request.client else None
    if auth_mgr.is_proxied(request.headers, client_host):
        ok_id, reason = auth_mgr.check_identity(request.headers)
        if not ok_id:
            return JSONResponse(status_code=403, content={"detail": reason})
    # If the device already holds a valid 30-day session cookie, never lock it out on a stale #pair= refresh.
    if auth_mgr.verify_session_cookie(request.cookies.get(SESSION_COOKIE_NAME)):
        return JSONResponse(content={"ok": True, "already_authenticated": True})
    ckey = auth_mgr.client_key(request.headers, client_host)
    if auth_mgr.is_login_rate_limited(ckey):
        return JSONResponse(status_code=429, content={"detail": "Too many failed attempts — wait 60s."})
    if not auth_mgr.consume_pair_code(body.code):
        auth_mgr.record_login_failure(ckey)
        return JSONResponse(
            status_code=401,
            content={"detail": "Pairing code expired or already used — refresh QR on your PC."},
        )
    auth_mgr.clear_login_failures(ckey)
    resp = JSONResponse(content={"ok": True})
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=auth_mgr.make_session_cookie(ttl_sec=30 * 86400),
        max_age=30 * 86400,
        httponly=True,
        samesite="lax",
        secure=auth_mgr.is_https(request.headers, request.url.scheme),
        path="/",
    )
    return resp


@app.get("/pair", response_class=HTMLResponse)
def pair_page(request: Request) -> HTMLResponse:
    client_host = request.client.host if request.client else None
    if auth_mgr.is_proxied(request.headers, client_host):
        return HTMLResponse("<h1>403 Local Desktop Only</h1>", status_code=403)
    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NeedleDrop — Phone Pairing</title>
<style>
  body { margin: 0; background: #0f1116; color: #e8ecf5; font-family: ui-monospace, Consolas, monospace; display: flex; align-items: center; justify-content: center; min-height: 100vh; }
  .card { background: #1b1f28; border: 2px solid #3a4254; padding: 24px; text-align: center; max-width: 380px; width: 92%; }
  h1 { font-size: 14px; letter-spacing: 0.12em; color: #9ec0ff; margin: 0 0 14px 0; }
  .qr { background: #fff; padding: 12px; display: inline-block; margin-bottom: 14px; }
  .qr svg { width: 220px; height: 220px; display: block; }
  .url { font-size: 12px; color: #00ff66; word-break: break-all; margin-bottom: 10px; }
  .hint { font-size: 11px; color: #8b96ad; margin-bottom: 14px; }
  button { font-family: inherit; font-weight: 700; padding: 10px 18px; background: #29303e; color: #00ff66; border: 2px solid #495267; cursor: pointer; }
</style>
</head>
<body>
  <div class="card">
    <h1>NEEDLEDROP // SCAN TO PAIR PHONE</h1>
    <div id="qr" class="qr">Loading...</div>
    <div id="url" class="url"></div>
    <div class="hint">Single-use QR or link · expires in 15 min · logs phone in for 30 days.</div>
    <div style="display:flex; gap:8px; justify-content:center;">
      <button onclick="loadQr()">NEW QR</button>
      <button id="copyBtn" onclick="copyLink()">COPY INVITE LINK</button>
    </div>
  </div>
<script>
let lastPairUrl = '';
async function loadQr() {
  const res = await fetch('/api/auth/pair-code', { method: 'POST' });
  const data = await res.json();
  document.getElementById('qr').innerHTML = data.svg || 'Error';
  document.getElementById('url').textContent = data.display_url || '';
  lastPairUrl = data.url || '';
}
async function copyLink() {
  if (!lastPairUrl) return;
  try {
    await navigator.clipboard.writeText(lastPairUrl);
    const b = document.getElementById('copyBtn');
    b.textContent = 'COPIED!';
    setTimeout(() => { b.textContent = 'COPY INVITE LINK'; }, 1500);
  } catch (_) {}
}
loadQr();
</script>
</body>
</html>"""
    return HTMLResponse(html)


@app.get("/api/audio/{track_id}")
def stream_audio(track_id: int, request: Request, quality: str = "original"):
    found = sonic.get_track_path(track_id)
    if not found:
        raise HTTPException(status_code=404, detail="Track not found")
    path_str, ext = found
    if quality == "mobile":
        path_str, ext = get_mobile_audio_path(track_id, path_str, ext)
    return _stream_audio_file(path_str, ext, request)


_FOLDER_ART_NAMES = (
    "cover.jpg",
    "cover.jpeg",
    "cover.png",
    "folder.jpg",
    "folder.png",
    "front.jpg",
    "front.png",
    "album.jpg",
)


@app.get("/api/artwork/{track_id}")
def get_artwork(track_id: int):
    cache_headers = {"Cache-Control": "private, max-age=86400"}
    found = sonic.get_track_path(track_id)
    if found and os.path.isfile(found[0]):
        path_str = found[0]
        try:
            import tinytag

            tag = tinytag.TinyTag.get(path_str, tags=False, duration=False, image=True)
            img = tag.images.front_cover or tag.images.any
            if img and img.data:
                return Response(
                    content=img.data,
                    media_type=img.mime_type or "image/jpeg",
                    headers=cache_headers,
                )
        except Exception:  # noqa: BLE001
            pass
        try:
            parent = Path(path_str).parent
            if parent.is_dir():
                by_low = {p.name.lower(): p for p in parent.iterdir() if p.is_file()}
                for name in _FOLDER_ART_NAMES:
                    cand = by_low.get(name)
                    if cand is not None and cand.stat().st_size <= 5 * 1024 * 1024:
                        mt = "image/png" if cand.suffix.lower() == ".png" else "image/jpeg"
                        return FileResponse(str(cand), media_type=mt, headers=cache_headers)
        except OSError:
            pass
    return FileResponse(str(ICONS_DIR / "icon-512.png"), media_type="image/png", headers=cache_headers)


@app.post("/api/audio/prefetch")
def prefetch_audio(body: PrefetchBody) -> dict[str, Any]:
    if body.quality != "mobile":
        return {"ok": True, "queued": 0}
    queued = 0
    for item in body.items[:3]:
        if item.is_generated and item.gen_id:
            found = generator.get_audio_path(item.gen_id)
            if found and prefetch_mobile_audio(f"gen_{item.gen_id}", found[0], found[1]):
                queued += 1
        elif item.is_favorite and item.fav_id:
            found = generator.get_favorite_audio_path(item.fav_id)
            if found and prefetch_mobile_audio(f"fav_{item.fav_id}", found[0], found[1]):
                queued += 1
        elif item.id is not None:
            try:
                tid = int(item.id)
            except (TypeError, ValueError):
                continue
            found = sonic.get_track_path(tid)
            if found and prefetch_mobile_audio(tid, found[0], found[1]):
                queued += 1
    return {"ok": True, "queued": queued}


@app.post("/api/client/log")
def client_log(body: ClientLogBody, request: Request) -> dict[str, Any]:
    ts = datetime.now(timezone.utc).isoformat()
    ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else "")
    rec = {
        "ts": ts,
        "ip": ip,
        "event": body.event,
        "client_id": body.client_id,
        "track_id": body.track_id,
        "artist": body.artist,
        "title": body.title,
        "ext": body.ext,
        "quality": body.quality,
        "attempt": body.attempt,
        "error_code": body.error_code,
        "ready_state": body.ready_state,
        "network_state": body.network_state,
        "current_time": body.current_time,
        "was_prefetched": body.was_prefetched,
        "detail": body.detail,
    }
    _append_playback_issue(rec)
    print(
        f"[playback] {body.event} track={body.track_id} ({body.artist} - {body.title}) "
        f"attempt={body.attempt} err={body.error_code} rs={body.ready_state} ns={body.network_state} detail={body.detail}",
        flush=True,
    )
    return {"ok": True}


@app.post("/alexa/webhook")
async def alexa_webhook(request: Request) -> JSONResponse:
    raw_body = await request.body()
    try:
        payload = json.loads(raw_body.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Payload must be a JSON object")
    except Exception:  # noqa: BLE001
        return JSONResponse(status_code=400, content={"detail": "Invalid JSON body"})

    client_host = request.client.host if request.client else None
    proxied = auth_mgr.is_proxied(request.headers, client_host)
    ok, code, reason = verify_alexa_request(request.headers, raw_body, payload, is_proxied=proxied)
    if not ok:
        return JSONResponse(status_code=code, content={"detail": reason})

    base_url = resolve_alexa_base_url(request.headers)
    resp = await asyncio.to_thread(alexa_handler.handle_request, payload, base_url)
    return JSONResponse(content=resp)


@app.get("/alexa/stream/{kind}/{item_id}")
def alexa_stream(kind: str, item_id: str, request: Request, exp: int = 0, sig: str = ""):
    if kind not in {"lib", "gen", "fav"}:
        raise HTTPException(status_code=404, detail="Invalid stream kind")
    item_key = f"{kind}:{item_id}"
    if not verify_media_token(auth_mgr.signing_key, "stream", item_key, exp, sig):
        raise HTTPException(status_code=403, detail="Invalid or expired stream signature")
    if kind == "gen":
        found = generator.get_audio_path(item_id)
        cache_key = f"gen_{item_id}"
    elif kind == "fav":
        found = generator.get_favorite_audio_path(item_id)
        cache_key = f"fav_{item_id}"
    else:
        try:
            tid = int(item_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid track id") from exc
        found = sonic.get_track_path(tid)
        cache_key = tid
    if not found:
        raise HTTPException(status_code=404, detail="Track not found")
    path_str, ext = get_mobile_audio_path(
        cache_key, found[0], found[1], passthrough_exts=ALEXA_PASSTHROUGH_EXTS
    )
    return _stream_audio_file(path_str, ext, request)


@app.get("/alexa/art/{track_id}")
def alexa_artwork(track_id: str, exp: int = 0, sig: str = ""):
    if not verify_media_token(auth_mgr.signing_key, "art", track_id, exp, sig):
        raise HTTPException(status_code=403, detail="Invalid or expired artwork signature")
    cache_headers = {"Cache-Control": "private, max-age=86400"}
    if track_id == "default":
        return FileResponse(str(ICONS_DIR / "icon-512.png"), media_type="image/png", headers=cache_headers)
    try:
        tid = int(track_id)
    except ValueError:
        return FileResponse(str(ICONS_DIR / "icon-512.png"), media_type="image/png", headers=cache_headers)
    return get_artwork(tid)


@app.get("/api/client/playback-issues")
def get_playback_issues(limit: int = 50) -> dict[str, Any]:
    lim = max(1, min(200, int(limit or 50)))
    if not PLAYBACK_ISSUES_PATH.is_file():
        return {"issues": []}
    out: list[dict[str, Any]] = []
    for line in PLAYBACK_ISSUES_PATH.read_text(encoding="utf-8").splitlines()[-lim:]:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return {"issues": out}


@app.get("/api/generate/status")
def generate_status(client_id: str | None = None) -> dict[str, Any]:
    return generator.check_health(client_id=client_id)


@app.post("/api/generate")
def generate_track(body: GenerateBody, request: Request) -> dict[str, Any]:
    client_host = request.client.host if request.client else None
    if auth_mgr.is_proxied(request.headers, client_host):
        ckey = auth_mgr.client_key(request.headers, client_host)
        if not auth_mgr.allow_generate(ckey):
            raise HTTPException(status_code=429, detail="Generation rate limit reached — wait a moment.")
    return generator.start_generation(
        prompt=body.prompt,
        title=body.title,
        instrumental=body.instrumental,
        duration_sec=body.duration_sec,
        explicit_duration=body.explicit_duration,
        continuous=body.continuous,
        after_current=body.after_current,
        client_id=body.client_id,
    )


@app.post("/api/generate/playing/{gen_id}")
def mark_generated_playing(gen_id: str) -> dict[str, Any]:
    generator.mark_playing(gen_id)
    return {"ok": True}


@app.post("/api/generate/stop")
def stop_generate(client_id: str | None = None) -> dict[str, Any]:
    return generator.stop_radio("user_stop", client_id=client_id)


@app.post("/api/generate/sleep")
def sleep_generate() -> dict[str, Any]:
    return generator.sleep_server("manual")


@app.get("/api/favorites")
def list_favorites() -> dict[str, Any]:
    return {"tracks": generator.list_favorites()}


@app.get("/api/favorites/{fav_id}/audio")
def stream_favorite(fav_id: str, request: Request, quality: str = "original"):
    found = generator.get_favorite_audio_path(fav_id)
    if not found:
        raise HTTPException(status_code=404, detail="Favorite track not found")
    path_str, ext = found
    if quality == "mobile":
        path_str, ext = get_mobile_audio_path(f"fav_{fav_id}", path_str, ext)
    return _stream_audio_file(path_str, ext, request)


@app.delete("/api/favorites/{fav_id}")
def delete_favorite(fav_id: str) -> dict[str, Any]:
    return generator.delete_favorite(fav_id)


@app.get("/api/generated/{gen_id}")
def stream_generated(gen_id: str, request: Request, quality: str = "original"):
    found = generator.get_audio_path(gen_id)
    if not found:
        raise HTTPException(status_code=404, detail="Generated track not found")
    path_str, ext = found
    if quality == "mobile":
        path_str, ext = get_mobile_audio_path(f"gen_{gen_id}", path_str, ext)
    return _stream_audio_file(path_str, ext, request)


@app.post("/api/generated/{gen_id}/keep")
def keep_generated(gen_id: str) -> dict[str, Any]:
    return generator.keep_track(gen_id)


@app.post("/api/generated/{gen_id}/trash")
def trash_generated(gen_id: str) -> dict[str, Any]:
    return generator.trash_track(gen_id)


@app.post("/api/dj/command")
async def dj_command(body: CommandBody, request: Request) -> dict[str, Any]:
    cid = _resolve_client_id(request, body.client_id)
    active_np = (
        body.now_playing
        if body.now_playing is not None
        else now_playing_by_client.get(cid, now_playing_state if cid == "desktop" else {})
    )
    res = sonic.handle_command(body.text, now_playing=active_np, alt_text=body.alt_text, client_id=cid)
    action = res.get("control_action")
    plan_intent = (res.get("plan") or {}).get("intent")
    if action in {"lock_artist", "unlock_artist"}:
        await hub.broadcast(
            {
                "type": "artist_lock",
                "client_id": cid,
                "locked_artist": res.get("locked_artist"),
                "vibe_mode": res.get("vibe_mode"),
                "session_label": res.get("session_label"),
            }
        )
    elif action == "stop_generate" or plan_intent in {"play", "bridge"} or (plan_intent in {"mood", "freeform"} and res.get("tracks")):
        generator.stop_radio("switched_to_library", client_id=cid)
    return res


@app.get("/api/dj/queue")
def dj_queue(request: Request, count: int = 15) -> dict[str, Any]:
    cid = _resolve_client_id(request)
    tracks = sonic.next_tracks(max(1, min(50, count)), client_id=cid)
    info = sonic.get_session_info(cid)
    return {
        "tracks": tracks,
        "session_label": info["session_label"],
        "locked_artist": info["locked_artist"],
        "vibe_mode": info["vibe_mode"],
        "active_mood": info["active_mood"],
    }


@app.get("/api/library/artists")
def library_artists(q: str = "", limit: int = 80) -> dict[str, Any]:
    return {"artists": sonic.browse_artists(query=q, limit=limit)}


@app.get("/api/library/genres")
def library_genres(limit: int = 50) -> dict[str, Any]:
    return {"genres": sonic.browse_genres(limit=limit)}


@app.post("/api/dj/freeform")
def dj_freeform(body: FreeformBody, request: Request) -> dict[str, Any]:
    cid = _resolve_client_id(request, body.client_id)
    res = sonic.start_freeform(count=body.count, client_id=cid)
    if res.get("tracks"):
        generator.stop_radio("switched_to_library", client_id=cid)
    return res


@app.post("/api/dj/filter")
def dj_filter(body: FilterPlayBody, request: Request) -> dict[str, Any]:
    cid = _resolve_client_id(request, body.client_id)
    res = sonic.play_filter(
        artist=body.artist,
        genre=body.genre,
        year_min=body.year_min,
        year_max=body.year_max,
        mood=body.mood,
        lock_artist=body.lock_artist,
        count=body.count,
        client_id=cid,
    )
    if res.get("tracks"):
        generator.stop_radio("switched_to_library", client_id=cid)
    return res


@app.post("/api/dj/lock-artist")
async def dj_lock_artist(body: LockArtistBody, request: Request) -> dict[str, Any]:
    cid = _resolve_client_id(request, body.client_id)
    res = sonic.set_artist_lock(body.artist, client_id=cid)
    await hub.broadcast(
        {
            "type": "artist_lock",
            "client_id": cid,
            "locked_artist": res.get("locked_artist"),
            "vibe_mode": res.get("vibe_mode"),
            "session_label": res.get("session_label"),
        }
    )
    return res


@app.post("/api/dj/next")
def dj_next(request: Request, count: int = 15) -> dict[str, Any]:
    cid = _resolve_client_id(request)
    tracks = sonic.next_tracks(max(1, min(50, count)), client_id=cid)
    info = sonic.get_session_info(cid)
    return {"tracks": tracks, "session_label": info["session_label"]}


@app.post("/api/dj/feedback")
def dj_feedback(body: FeedbackBody, request: Request) -> dict[str, Any]:
    cid = _resolve_client_id(request, body.client_id)
    return sonic.record_feedback(body.track_id, body.event, client_id=cid)


@app.post("/api/dj/mode")
async def dj_mode(body: ModeBody, request: Request) -> dict[str, Any]:
    cid = _resolve_client_id(request, body.client_id)
    try:
        mode = sonic.set_mode(body.mode, client_id=cid)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await hub.broadcast({"type": "mode", "client_id": cid, "mode": mode})
    return {"mode": mode}


@app.post("/api/now-playing")
async def set_now_playing(track: dict[str, Any], request: Request) -> dict[str, Any]:
    global now_playing_state
    cid = _resolve_client_id(request, track.get("client_id") if isinstance(track.get("client_id"), str) else None)
    now_playing_by_client[cid] = track
    if cid == "desktop":
        now_playing_state = track
    tid = track.get("id")
    if track.get("is_generated") and track.get("gen_id"):
        generator.mark_playing(str(track["gen_id"]))
    elif tid is not None and not track.get("is_generated"):
        try:
            sonic.mark_played(int(tid), client_id=cid)
        except (TypeError, ValueError):
            pass
    await hub.broadcast({"type": "now_playing", "client_id": cid, "track": track})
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


@app.post("/api/voice/upload")
async def voice_upload(request: Request) -> dict[str, Any]:
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    if len(data) > 6 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio upload exceeds 6 MB limit")

    import av

    def _decode_and_transcribe(raw_bytes: bytes) -> str:
        chunks: list[np.ndarray] = []
        max_samples = 16000 * 25
        total = 0
        with av.open(io.BytesIO(raw_bytes), mode="r") as container:
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            if audio_stream is None:
                raise ValueError("No audio stream found in upload")
            resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=16000)
            for frame in container.decode(audio_stream):
                for rf in resampler.resample(frame):
                    arr = rf.to_ndarray()
                    mono = np.asarray(arr[0] if arr.ndim == 2 else arr, dtype=np.float32)
                    if mono.size:
                        chunks.append(mono)
                        total += mono.size
                        if total >= max_samples:
                            break
                if total >= max_samples:
                    break
        if not chunks:
            return ""
        wav = np.concatenate(chunks)[:max_samples].astype(np.float32)
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak < 1e-4:
            return ""
        gain = min(25.0, 0.85 / peak)
        wav = np.clip(wav * gain, -1.0, 1.0).astype(np.float32)
        return ml_worker.transcribe(
            wav,
            model_name=voice_listener.model_name,
            cache_dir=voice_listener.cache_dir,
            initial_prompt=INITIAL_PROMPT,
        ).strip()

    try:
        text = await asyncio.to_thread(_decode_and_transcribe, data)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Audio decode/transcribe failed: {type(exc).__name__}: {exc}") from exc
    return {"ok": True, "text": text}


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
    client_host = ws.client.host if ws.client else None
    ok, _code, _reason = auth_mgr.check_request_auth(ws.headers, ws.cookies, client_host)
    if not ok:
        await ws.close(code=4401)
        return
    client_id = (ws.query_params.get("client_id") or "desktop").strip() or "desktop"
    await ws.accept()
    hub.clients.add(ws)
    hub.client_ids[ws] = client_id
    try:
        await ws.send_json(
            {
                "type": "init",
                "ducking": duck_monitor.get_state(),
                "hotkeys": hotkey_manager.get_state(),
                "voice": voice_listener.get_state(),
                "wakeword": wake_listener.get_state(),
                "generator": generator.check_health(client_id=client_id),
                "now_playing": now_playing_by_client.get(
                    client_id, now_playing_state if client_id == "desktop" else {}
                ),
                "vibe_mode": sonic.get_session_info(client_id)["vibe_mode"],
            }
        )
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive_text(), timeout=25.0)
                if msg == "ping":
                    await ws.send_json({"type": "pong"})
            except asyncio.TimeoutError:
                await ws.send_json({"type": "ping"})
    except WebSocketDisconnect:
        hub.clients.discard(ws)
        hub.client_ids.pop(ws, None)
    except Exception:  # noqa: BLE001
        hub.clients.discard(ws)
        hub.client_ids.pop(ws, None)
