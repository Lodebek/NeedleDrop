# NeedleDrop — Architecture

NeedleDrop is a local-first, Winamp-inspired Windows desktop DJ designed around four strict principles:

1. **Your real library first, strictly read-only:** Never modifies, moves, renames, or deletes any file in your music folder.
2. **Zero creepy mood tracking:** No webcam analysis, no email scraping — vibe steering comes from explicit DJ commands, `<15s` skips, full listens, and stars.
3. **Hands-free control & remote PWA:** Global press-any-key Windows hook (`WH_KEYBOARD_LL`), optional offline `"Hey DJ"` wake word (Vosk + Whisper), a LAN Wi-Fi remote (`/remote`), and an installable HTTPS Mobile/Car streaming PWA (`/car`) with zero-port-forwarding auth.
4. **Local AI radio as a second gear (24/7 low-memory):** Heavy ML models (`faster-whisper`, CPU `CLAP` text encoding, and ACE-Step 1.5) run on demand and auto-exit when idle so NeedleDrop sits around `~0.7–1.0 GB` total commit during 24/7 operation.

---

## System Diagram

```mermaid
flowchart LR
    subgraph UI["Desktop & Remote"]
        Deck["Electron Winamp-style Deck\n(desktop/)"]
        Car["Mobile / Car PWA (/car)\nDual-Audio + Watchdog"]
        Phone["Wi-Fi Phone Remote\n(/remote)"]
        Echo["Amazon Echo\n(Private Dev Skill)"]
    end

    subgraph Backend["FastAPI Backend (127.0.0.1:8787, server/)"]
        API["app.py\nHTTP 206 Audio + Artwork + WS"]
        Auth["auth.py\nQR Pairing & HMAC Auth"]
        AlexaMod["alexa.py\nPer-Echo AudioPlayer Skill"]
        Trans["transcode.py\n160k MP3 + 2-Worker Prefetch"]
        Sonic["sonic.py\nCLAP + Per-Device Vibe Memory"]
        Brain["dj_brain.py\nFast-Paths + Ollama"]
        Duck["ducking.py\nWindows WASAPI Monitor"]
        Keys["hotkeys.py\nWH_KEYBOARD_LL Hook"]
        Wake["wakeword.py\nOffline Vosk (Silence Gate)"]
        Voice["voice.py\nMic Capture & Endpointing"]
        Gen["generator.py\nAI Radio + Auto-Sleep"]
    end

    subgraph Data["Local Data (gitignored)"]
        DB["data/library.db\nSQLite + fp16 CLAP vectors"]
        State["data/session_state.json\nVibe Memory"]
        TCache["data/transcode_cache/\n25-file LRU MP3"]
        Issues["data/playback_issues.jsonl\nStall/Skip Log"]
        Plex["Music Folder\n(read-only)"]
        Stage["data/generated/\nTemp AI tracks"]
        Fav["data/favorites/\nKept AI tracks"]
    end

    subgraph Sidecars["On-Demand Local AI Sidecars"]
        MLW["ml_worker.py\nWhisper + CLAP (idle-reaped)"]
        Ollama["Ollama (:11434)\nqwen2.5:3b"]
        Ace["ACE-Step 1.5 (:8001)\nisolated .venv + nano-vllm"]
    end

    Deck <-->|HTTP 206 / WS| API
    Car <-->|HTTPS Proxy| Auth
    Auth <--> API
    Phone <-->|HTTP / WS| API
    Echo <-->|HTTPS /alexa| AlexaMod
    AlexaMod --> Sonic
    AlexaMod --> Gen
    AlexaMod --> Trans
    API --> Trans
    API --> Sonic
    API --> Brain
    API --> Duck
    API --> Keys
    API --> Wake
    API --> Voice
    API --> Gen
    API --> Issues
    Trans --> TCache
    Sonic --> DB
    Sonic --> State
    API -->|read-only stream| Plex
    Brain --> Ollama
    Voice --> MLW
    Sonic --> MLW
    Gen --> Ace
    Gen --> Stage
    Gen --> Fav
    Wake --> Voice
```

---

## Components

### 1. Read-Only Library Indexer (`indexer/`)
- **Pass 1 (`scan_metadata.py`):** Recursive, incremental scan extracting audio tags and stream properties (FLAC, MP3, WAV, M4A, OGG, Opus, etc.) via `tinytag` (MIT, with read-only `PyAV` fallback) into SQLite (`data/library.db`, WAL mode). Non-audio files are counted without crashing.
- **Pass 2 (`embed_clap.py`):** Resumable GPU indexer computing normalized 512-dim fp16 embeddings using `laion/larger_clap_music` (`Apache-2.0`). Audio decoding uses `PyAV` (no system `ffmpeg` required) with `soundfile` fallback.
- **Report (`report.py`):** Summarizes library size, format breakdown, tag health, duplicate candidates, and embedding coverage in Markdown.

### 2. FastAPI Backend (`server/`)
- **`app.py` (`127.0.0.1:8787 --no-access-log`):** Serves HTTP 206 byte-range audio streaming (`Cache-Control: private, max-age=3600`) for library (`/api/audio/{id}`), generated (`/api/generated/{gen_id}`), and favorite (`/api/favorites/{fav_id}/audio`) tracks, read-only album artwork (`GET /api/artwork/{track_id}` via `tinytag` embedded cover → folder art → `icon-512.png`), background pre-transcode (`POST /api/audio/prefetch`), playback issue logging (`POST /api/client/log`, `GET /api/client/playback-issues`), client-scoped WebSocket `/ws` with 25s ping/pong keepalive (and `X-NeedleDrop-Client` routing for `generate`, `artist_lock`, `mode`, and `now_playing`), `/alexa/*` routes (bypassing cookie middleware in favor of Alexa cryptographic/HMAC auth), `/car` PWA + `/sw.js` (v2, never intercepts `/api/*`, `/ws`, or `Range` requests), local-only `/pair`, and `/remote`. Caps BLAS/OpenMP threads to `1` before numpy/scipy imports.
- **`alexa.py`:** Optional self-hosted private Amazon Alexa Custom `AudioPlayer` skill backend (`docs/alexa_interaction_model.json`). Validates `SignatureCertChainUrl`, X.509 cert chain & `echo-api.amazon.com` SAN, RSA request signature, `±150s` UTC timestamp skew, and `NEEDLEDROP_ALEXA_SKILL_ID` from `.env`. Issues short-lived HMAC-SHA256 signed URLs for `/alexa/stream/{kind}/{item_id}` (160 kbps MP3) and `/alexa/art/{track_id}`. Tracks per-Echo `AlexaDeviceState` keyed by hashed `context.System.device.deviceId` (isolated queue, offset, loop, history, and `SonicEngine`/`generator` `client_id`), runs non-blocking background FLAC→MP3 prewarm so webhooks reply in `< 0.5s`, keeps sessions sticky on misses/fallbacks, and handles all 11 invocation-exempt AudioPlayer built-in intents plus `WhatsPlayingIntent`, `MoreLikeThisIntent`, and `StopAIIntent`.
- **`auth.py`:** Stdlib `.env` loader (`NEEDLEDROP_REMOTE_URL`, optional `NEEDLEDROP_ALLOWED_USERS`), 256-bit remote token and HMAC signing key stored in `data/auth.json`, loopback bypass only when no reverse-proxy headers are present, single-use 15-minute QR pairing codes, 30-day `HttpOnly; SameSite=Lax; Secure` cookies, login and `/api/generate` rate limits, and WebSocket `4401` enforcement.
- **`transcode.py`:** Strictly read-only `PyAV` `libmp3lame` `160 kbps` MP3 transcoder with a bounded 25-file LRU disk cache (`data/transcode_cache/`), a 2-worker background `prefetch_mobile_audio()` pool, `is_mobile_audio_cached()` helper, and `ALEXA_PASSTHROUGH_EXTS` (transcodes `.ogg`/`.opus` to MP3 for Alexa while keeping `/car` passthrough intact).
- **`ml_worker.py`:** Idle-reaped JSON-over-stdio subprocess hosting `faster-whisper` (`small.en`, CPU int8) and CPU `CLAP` text encoding (`NEEDLEDROP_ML_IDLE_SEC=300`), releasing `ctranslate2`/`torch` Windows private commit completely when idle.
- **`sonic.py`:** Loads all CLAP embeddings into memory (`float32` normalized matrix), delegating text-query encoding to `ml_worker.py` (0 MB VRAM). Stores lightweight per-device `ClientSession` state (max 64 LRU: `session_vec`, `session_label`, `session_context`, `active_mood`, `locked_artist`, `vibe_mode`, `recent_ids`, `recent_artists`, and per-context `vibe_memory`, max 32 LRU blended 70/30 on return) persisted atomically as v2 JSON in `data/session_state.json` (auto-migrating legacy v1 flat files into `"desktop"`). Includes canonical fuzzy title index (recovers Whisper mishearings), quality-first deduplication (FLAC > WAV > MP3), studio-over-live ranking, era/genre/artist filtering, audio-to-audio archetype centroids for **8 Moods**, `locked_artist`, and `start_freeform()`.
- **`dj_brain.py`:** Translates natural speech/text into structured JSON playback plans (`play`, `generate`, `stop_generate`, `bridge`, `lock_artist`, `unlock_artist`, `mood`, `freeform`, `skip`, `pause`, `resume`, `star`, `ignore`). Deterministic `< 5ms` fast-paths handle simple artist, mood, lock/unlock, freeform, stop-AI, and bare control commands before falling back to local **Ollama (`qwen2.5:3b`, `keep_alive=5m`)** or optional OpenRouter. Fuses Vosk + Whisper transcripts, applies stopword guards against false artist matches, and strips artist/song echoes from AI generation captions.
- **`ducking.py`:** Polls active Windows WASAPI audio sessions via `pycaw` every 350ms (ignoring Electron's own PIDs) with periodic `gc.collect()`. When another app (browser/YouTube, calls, games) emits audio, the deck smoothly fades out and pauses, then fades back in after a configurable silence delay.
- **`hotkeys.py`:** Stdlib `ctypes` Windows low-level keyboard hook (`WH_KEYBOARD_LL`) supporting press-any-key capture for global shortcuts and Logitech/Windows media keys (e.g., `Media Select (Music)`, `Media Next`, `Media Play/Pause`).
- **`wakeword.py`:** 100% offline full-vocabulary Vosk listener (`vosk-model-small-en-us-0.15`, `Apache-2.0`) with bounded audio queue (`maxsize=40`) and RMS silence gate, matching finalized `"Hey DJ"` / `"Hey NeedleDrop"` utterances with a 12-second rolling ring buffer for one-breath commands. Automatically releases the microphone whenever external audio is ducked or active dictation is running.
- **`voice.py`:** Audio capture with adaptive noise floor, auto-gain normalization for far-field webcam mics, and 2.6s silence endpointing; invokes `ml_worker.py` on demand without importing `ctranslate2` into the backend process.
- **`generator.py`:** Continuous AI Radio manager calling the isolated ACE-Step 1.5 HTTP API (`127.0.0.1:8001`). Features:
  - **On-demand lifecycle:** Auto-starts ACE-Step 1.5 on first Riff/Generate request and auto-terminates it after idle timeout (`NEEDLEDROP_ACESTEP_IDLE_SEC=600`) to reclaim ~15 GB commit and VRAM.
  - **Fast-Start ramp:** Track #1 = `45s` → Track #2 = `90s` → Track #3+ = `120s` (or direct `90s` → `120s` for `after_current=True` riffs, honoring explicit spoken durations).
  - **Per-client isolation:** Tags jobs and WS events by `client_id` so desktop and phone never hijack each other; serves ready `pending_tracks` via scoped `GET /api/generate/status?client_id=...` and WS `init`.
  - **Epoch-based cancellation & Keep/Trash staging:** Switching AI genres or exiting discards stale jobs cleanly; temp 48 kHz FLAC files live in `data/generated/` (auto-pruned past 8 unkept files), and **Keep** copies to `data/favorites/`.
- **`car.html`:** Standalone, relative-URL mobile/car PWA sending `X-NeedleDrop-Client` on API calls, with dual `<audio>` pre-buffering (`audioA`/`audioB`), `4.5s`/`7s` stall watchdog (2 cache-busted retries + auto-skip logging), live LCD state pill, exponential-backoff WS reconnect (`2s → 15s`), 4s HTTP fallback polling during AI generation, full Bluetooth AVRCP `MediaSession` artwork + `setPositionState` + steering-wheel handlers, non-interrupting artist lock, toggleable Mood pills + `🎲 FREEFORM`, and `localStorage` playback resume (`nd_playback_state`).

### 3. Winamp-Inspired Desktop Deck (`desktop/`)
- Lightweight frameless Electron app with vanilla HTML/CSS/JS — zero bundler required (sends `X-NeedleDrop-Client: desktop` and syncs desktop `MediaSession` artwork + `setPositionState`).
- Recessed LCD clock, 20-bar Web Audio API spectrum analyzer with peak caps (throttled to ~25 FPS and paused when audio is paused or hidden), smooth `GainNode` ducking/voice-dip, Windowshade mode, system tray icon, single-instance lock, expandable playlist/settings drawer, inline **`PHONE`** QR pairing overlay, **`⚡ RIFF`** / **`■ STOP AI`** button, playable **`★ AI FAVS`** tab, microphone selector, and a live Press-Any-Key configurator overlay.

### 4. Python Isolation, VRAM & 24/7 Memory Budget
- **Idle budget (`scripts/check_footprint.py`):** Backend `<= 1,100 MB` commit, Electron `<= 400 MB` commit, ACE-Step and `ml_worker.py` asleep (`0 MB` VRAM).
- **NeedleDrop `.venv`:** `transformers 5.x` + `torch` (CLAP CPU search and Whisper CPU run in idle-reaped `ml_worker.py`; Vosk runs on CPU = **0 MB VRAM** during playback).
- **ACE-Step 1.5 `.venv`:** Isolated under `upstream/ACE-Step-1.5/.venv` (managed with `uv`, pinning `transformers>=4.51,<4.58` + `torch==2.7.1+cu128` + `nano-vllm` + `flash-attn`). Auto-started on demand and auto-stopped when idle; runs `acestep-v15-turbo` + `acestep-5Hz-lm-0.6B` with CPU offloading and `batch_size=1`.
- **Ollama:** `qwen2.5:3b` (`keep_alive=5m`, ~2.2 GB VRAM when active).
