# NeedleDrop — Architecture

NeedleDrop is a local-first, Winamp-inspired Windows desktop DJ designed around four strict principles:

1. **Your real library first, strictly read-only:** Never modifies, moves, renames, or deletes any file in your music folder.
2. **Zero creepy mood tracking:** No webcam analysis, no email scraping — vibe steering comes from explicit DJ commands, `<15s` skips, full listens, and stars.
3. **Hands-free control:** Global press-any-key Windows hook (`WH_KEYBOARD_LL`), optional offline `"Hey DJ"` wake word (Vosk + Whisper), and a LAN Wi-Fi phone remote.
4. **Local AI radio as a second gear:** When your library doesn't match the mood, an isolated ACE-Step 1.5 sidecar generates endless copyright-clean audio locally on an RTX GPU and plays it inside the same deck with one-click **Keep / Trash**.

---

## System Diagram

```mermaid
flowchart LR
    subgraph UI["Desktop & Remote"]
        Deck["Electron Winamp-style Deck\n(desktop/)"]
        Phone["Wi-Fi Phone Remote\n(/remote)"]
    end

    subgraph Backend["FastAPI Backend (:8787, server/)"]
        API["app.py\nHTTP 206 Audio + WS Hub"]
        Sonic["sonic.py\nIn-memory CLAP + Vibe Compass"]
        Brain["dj_brain.py\nOllama qwen2.5:3b / OpenRouter"]
        Duck["ducking.py\nWindows WASAPI Monitor"]
        Keys["hotkeys.py\nWH_KEYBOARD_LL Hook"]
        Wake["wakeword.py\nOffline Vosk ('Hey DJ')"]
        Voice["voice.py\nfaster-whisper small.en (CPU)"]
        Gen["generator.py\nAI Radio Manager + Epoch Queue"]
    end

    subgraph Data["Local Data (gitignored)"]
        DB["data/library.db\nSQLite + fp16 CLAP vectors"]
        Plex["Music Folder\n(read-only)"]
        Stage["data/generated/\nTemp AI tracks"]
        Fav["data/favorites/\nKept AI tracks"]
    end

    subgraph Sidecars["Local AI Sidecars"]
        Ollama["Ollama (:11434)\nqwen2.5:3b"]
        Ace["ACE-Step 1.5 (:8001)\nisolated .venv + nano-vllm"]
    end

    Deck <-->|HTTP 206 / WS| API
    Phone <-->|HTTP / WS| API
    API --> Sonic
    API --> Brain
    API --> Duck
    API --> Keys
    API --> Wake
    API --> Voice
    API --> Gen
    Sonic --> DB
    API -->|read-only stream| Plex
    Brain --> Ollama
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
- **`app.py` (`0.0.0.0:8787`):** Serves HTTP 206 byte-range audio streaming for both local library tracks (`/api/audio/{id}`) and AI tracks (`/api/generated/{gen_id}`), WebSocket event broadcast (`/ws`), control endpoints, and the LAN phone remote (`/remote`).
- **`sonic.py`:** Loads all CLAP embeddings into memory (`float32` normalized matrix) and runs text-query encoding on **CPU (0 MB VRAM)** so it never contends with ACE-Step 1.5 on the GPU. Handles quality-first deduplication (FLAC > WAV > MP3), studio-over-live version ranking, era filtering, sonic bridges, and skip-driven vibe compass updates.
- **`dj_brain.py`:** Translates natural speech/text into structured JSON playback plans (`play`, `generate`, `stop_generate`, `bridge`, `skip`, `pause`, `resume`, `star`, `ignore`) using local **Ollama (`qwen2.5:3b`)** by default (or optional OpenRouter). Combines dual Vosk + Whisper transcripts to recover proper artist names, applies stopword guards against false artist matches, and strips artist/song echoes from AI generation captions.
- **`ducking.py`:** Polls active Windows WASAPI audio sessions via `pycaw` every 250ms (ignoring Electron's own PIDs). When another app (browser/YouTube, calls, games) emits audio, the deck smoothly fades out and pauses, then fades back in after a configurable silence delay.
- **`hotkeys.py`:** Stdlib `ctypes` Windows low-level keyboard hook (`WH_KEYBOARD_LL`) supporting press-any-key capture for global shortcuts and Logitech/Windows media keys (e.g., `Media Select (Music)`, `Media Next`, `Media Play/Pause`).
- **`wakeword.py`:** 100% offline full-vocabulary Vosk listener (`vosk-model-small-en-us-0.15`, `Apache-2.0`) matching finalized `"Hey DJ"` / `"Hey NeedleDrop"` utterances with a 12-second rolling audio ring buffer for one-breath commands (e.g. *"Hey DJ, generate me some coffee house jazz"*). Automatically releases the microphone whenever external audio is ducked or active dictation is running.
- **`voice.py`:** On-demand local `faster-whisper` (`small.en`, CPU int8, 0 MB VRAM) with adaptive noise floor, auto-gain normalization for far-field webcam mics, and 2.6s silence endpointing.
- **`generator.py`:** Continuous AI Radio manager calling the isolated ACE-Step 1.5 HTTP API (`127.0.0.1:8001`). Features:
  - **Fast-Start ramp:** Track #1 = `45s` → Track #2 = `90s` → Track #3+ = `120s` (honoring explicit spoken durations when given).
  - **Background prefetch:** Triggered automatically via `POST /api/now-playing`, capped at 1 track buffered ahead.
  - **Epoch-based cancellation:** Switching AI genres or returning to the library discards stale jobs cleanly.
  - **Keep / Trash staging:** Temp 48 kHz FLAC files live in `data/generated/` (auto-pruned past 8 unkept files); **Keep** copies to `data/favorites/`.

### 3. Winamp-Inspired Desktop Deck (`desktop/`)
- Lightweight frameless Electron app with vanilla HTML/CSS/JS — zero bundler required.
- Recessed LCD clock, 20-bar Web Audio API spectrum analyzer with peak caps, smooth `GainNode` ducking/voice-dip, Windowshade mode, system tray icon, expandable playlist/settings drawer, microphone selector, and a live Press-Any-Key configurator overlay.

### 4. Python Isolation & VRAM Budget (12GB GPU Baseline)
- **NeedleDrop `.venv`:** `transformers 5.x` + `torch` (CLAP CPU search, Whisper CPU, Vosk CPU = **0 MB VRAM** during playback).
- **ACE-Step 1.5 `.venv`:** Isolated under `upstream/ACE-Step-1.5/.venv` (managed with `uv`, pinning `transformers>=4.51,<4.58` + `torch==2.7.1+cu128` + `nano-vllm` + `flash-attn`). Runs `acestep-v15-turbo` + `acestep-5Hz-lm-0.6B` with CPU offloading and `batch_size=1`.
- **Ollama:** `qwen2.5:3b` (~2.2 GB VRAM).
