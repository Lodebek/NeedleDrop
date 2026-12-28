# NeedleDrop

**Winamp-inspired, hands-free desktop & mobile DJ for your local music library—with persistent Vibe Memory, zero-port-forwarding remote streaming, and on-demand local AI radio.**

NeedleDrop indexes the music you already own (strictly read-only), lives in a compact retro Winamp-style Windows deck (and an installable phone/car PWA), smoothly **auto-ducks** whenever YouTube, calls, or games play audio, listens locally for **"Hey DJ"** or any keyboard media key, idles at **~1 GB total commit** for 24/7 operation, and—when your library doesn't hit the spot—auto-starts **endless local AI radio** on your RTX GPU and puts it back to sleep when idle.

<p align="center">
  <img src="docs/screenshots/deck.png" alt="NeedleDrop Winamp-inspired desktop deck" width="420" />
  &nbsp;&nbsp;
  <img src="docs/screenshots/keys.png" alt="NeedleDrop press-any-key configurator" width="420" />
</p>

---

## Why NeedleDrop?

Most music players force a bad choice: manually hunt through gigabytes of messy folders, or hand your listening over to a cloud algorithm. And most AI music repos are bare web forms that never leave the browser.

NeedleDrop treats local music and local AI as one cohesive desktop product:

- **Read-only local library first:** Recursively indexes FLAC, MP3, WAV, M4A, OGG, Opus, and more into SQLite with `laion/larger_clap_music` embeddings—never touching or moving a single file in your music folder.
- **Natural-language DJ brain + instant fast-paths:** Runs locally via **Ollama (`qwen2.5:3b`)** (or optional OpenRouter). Fuzzy song-title matching recovers offline speech mishearings, while deterministic **`< 5ms` fast-paths** handle simple artist, mood, lock/unlock, freeform, and playback commands with zero LLM wait. Handles era requests (*"90s Cake radio hits"*), version follow-ups (*"give me the studio version"*), and **sonic bridges** (*"bridge Yes to Miles Davis"*).
- **Skip-driven Vibe Compass & Persistent Vibe Memory:** No creepy webcam or email mood tracking. Early skips push recommendations away; full listens and `★ STAR` pull them closer (`DRIFT` / `LOCK` / `EXPLORE` modes). Active session state persists across restarts (`data/session_state.json`), and per-context **Vibe Memory** blends `70%` of your steered vibe when returning to a Genre or Mood.
- **Mobile / Car Streaming PWA (`/car`):** Installable Home Screen app with:
  - Read-only **`160 kbps` MP3** mobile transcoding (with **`HI-FI`** toggle) and bounded 25-file LRU disk cache.
  - Background next-track pre-transcoding + **dual-`<audio>` pre-buffering** for near-gapless playback.
  - Fast **stall watchdog** (`4.5s` start / `7s` mid-track) with 2 automatic cache-busted retries, auto-skip, and issue logging (`data/playback_issues.jsonl`), plus a live LCD status pill (`● PLAYING`, `◐ BUFFERING…`, `↻ RETRYING`, `❚❚ PAUSED`).
  - Push-to-talk **Voice Request**, full **Bluetooth AVRCP / Lock Screen `MediaSession`** metadata (real embedded/folder album art via `/api/artwork/{id}`, live elapsed/total progress via `setPositionState`, and steering-wheel transport controls — also enabled on the Electron desktop deck), **8 audio-archetype Moods** (`Gym`, `Driving`, `Morning`, `Focus`, `Chill`, `Upbeat`, `Acoustic`, `Late Night`) + Decades + **`🎲 FREEFORM`** escape, non-interrupting **Lock Artist**, flat `QUEUE | ARTISTS | GENRES | ★ FAVS` tabs, and 7-day `localStorage` playback resume.
- **Per-device session isolation (`~0` extra RAM):** Every phone/browser (`nd_client_id`), desktop (`desktop`), and Amazon Echo (`deviceId`) automatically gets its own independent artist lock, active mood, Vibe Memory, played history, and AI Radio queue—all sharing the single read-only in-memory CLAP matrix and MP3 cache.
- **Optional private Amazon Alexa skill (Development Mode):** Ships with a self-hosted `AudioPlayer` webhook (`server/alexa.py`) and starter interaction model (`docs/alexa_interaction_model.json`) so you can run your own private Development-Mode skill in your own Amazon Developer Console (no store submission or certification needed). Locked strictly to your own `NEEDLEDROP_ALEXA_SKILL_ID` in `.env` with full Amazon X.509 cert-chain/RSA verification, short-lived HMAC-signed MP3 & artwork URLs, non-blocking background FLAC→MP3 transcoding, and all 11 direct AudioPlayer voice controls (`next`, `previous`, `pause`, `stop`, `resume`, `start over`, `repeat`, `loop on/off`, `shuffle`, `shuffle off`).
- **Zero-port-forwarding remote access & QR pairing:** Binds strictly to `127.0.0.1:8787` (works behind **Tailscale Serve/Funnel** or **Cloudflare Tunnel** with zero open router or firewall ports). Click **`PHONE`** on the desktop deck for a single-use 15-minute QR code or invite link that issues a 30-day `HttpOnly; SameSite=Lax; Secure` HMAC session cookie, protected by login/`/api/generate` rate limits and WebSocket auth.
- **24/7 Low-Memory Architecture (`~1 GB` idle commit):** Runs `faster-whisper` and CPU `CLAP` text encoding inside an idle-reaped subprocess (`server/ml_worker.py`, default 300s idle exit), auto-starts/auto-sleeps ACE-Step 1.5 on demand (default 600s idle), caps BLAS/OpenMP threads, applies an RMS silence gate to Vosk, pauses/throttles the desktop spectrum analyzer when idle or hidden, and verifies budgets via `scripts/check_footprint.py`.
- **Windows WASAPI auto-ducking:** Detects active external audio sessions (`chrome.exe`, calls, games), fades NeedleDrop out and pauses automatically, then fades gently back in after a configurable quiet delay.
- **Hands-free control (feet on the desk):**
  - **Press-Any-Key Configurator:** Low-level Windows hook (`WH_KEYBOARD_LL`) captures dead keys and Logitech/media keys (e.g. `Media Select (Music)`, `Media Next`, `Media Play/Pause`).
  - **100% offline `"Hey DJ"` wake word:** Full-vocabulary Vosk listener with a rolling audio buffer for one-breath commands, automatically releasing the mic during calls or YouTube playback.
  - **Local Whisper dictation:** `faster-whisper` (`small.en`, CPU int8) fused with Vosk transcripts for accurate artist names.
  - **LAN Wi-Fi Phone Remote:** Open `http://<your-ip>:8787/remote` on your home network for quick Skip / Star / Play / DJ command buttons.
- **Endless Local AI Radio & Riffing (ACE-Step 1.5 + `nano-vllm`):**
  - Say *"Hey DJ, generate me some coffee house jazz"* to launch an endless local station with a **Fast-Start ramp** (`45s` opener → `90s` → `120s`), or tap **`⚡ RIFF THIS`** / say *"riff on this track"* to queue a copyright-clean AI variation right behind the current song (`after_current=True`).
  - Per-`client_id` isolation keeps desktop and phone AI sessions from hijacking each other; WebSocket reconnects deliver any ready `pending_tracks` automatically.
  - Instant **`■ STOP AI`** purges queued temp AI tracks and returns straight to your library (preserving any active artist lock). One-click **`★ STAR / KEEP AI`** saves favorites to `data/favorites/`.

---

## Real-World Performance (RTX 3060 12GB)

| Workload | Configuration | Measured Speed |
| :--- | :--- | :--- |
| **Library Indexing (Pass 2)** | `laion/larger_clap_music`, fp16 CUDA | **~11 tracks/s** (~1,000 tracks in ~90s) |
| **AI Radio — Warm 45s Opener** | ACE-Step 1.5 turbo + `0.6B` LM (`pt` backend) | `34.1s` |
| **AI Radio — Warm 45s Opener** | ACE-Step 1.5 turbo + `0.6B` LM (`nano-vllm`) | **`12.6s`** (**2.7× faster**) |
| **AI Radio — Warm 90s Track** | ACE-Step 1.5 turbo + `0.6B` LM (`nano-vllm`) | **`19.4s`** (**4.6× faster than real time**) |
| **CLAP Search / Whisper / Vosk** | CPU int8 / fp32 in-memory | **0 MB VRAM** (never fights AI generation) |
| **24/7 Idle Footprint (Backend + Electron)** | ACE-Step & ML Worker asleep | **~0.7–1.0 GB total commit, 0 MB VRAM** |
| **Simple Voice Fast-Paths** | Artist / Mood / Lock / Freeform | **`< 100 ms` server latency** (skips Ollama) |

*Cold first track after starting ACE-Step 1.5 takes ~99s due to one-time model loading and `nano-vllm` CUDA graph compilation; every track after that is 12–19s.*

---

## Architecture

```mermaid
flowchart LR
    Deck["Electron Winamp-style Deck\n(desktop/)"] <-->|HTTP 206 / WS| API["FastAPI Backend\n(127.0.0.1:8787)"]
    Car["Mobile / Car PWA (/car)\nDual-Audio + Watchdog"] <-->|HTTPS Proxy| Auth["auth.py\nQR Pairing & HMAC Cookie"]
    Alexa["Amazon Echo\n(Private Dev Skill)"] <-->|HTTPS /alexa| API
    Auth <--> API
    API --> Transcode["transcode.py\n160k MP3 + Prefetch"]
    API --> Sonic["CLAP Sonic Engine +\nPer-Device Vibe Memory"]
    API --> Brain["DJ Brain\nFast-Paths + Ollama"]
    API --> Duck["WASAPI Auto-Duck\n(pycaw)"]
    API --> Keys["WH_KEYBOARD_LL\nPress-Any-Key Hook"]
    API --> Wake["Vosk Wake Word\n(RMS Silence Gate)"]
    API --> ML["ml_worker.py (idle-reaped)\nWhisper small.en + CLAP"]
    API --> Gen["AI Radio Manager\n(Auto-Start / Auto-Sleep)"]
    Gen --> Ace["ACE-Step 1.5 (:8001)\nisolated .venv + nano-vllm"]
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design breakdown.

---

## Quickstart (Windows)

### Prerequisites
- **Windows 10/11** (required for WASAPI auto-ducking and `WH_KEYBOARD_LL` hotkeys)
- **Python 3.11**
- **Node.js 20+** (`npm`)
- **Ollama** with `qwen2.5:3b` (`ollama pull qwen2.5:3b`)
- **NVIDIA GPU (recommended, 8–12GB+ VRAM)** for fast CLAP indexing and local AI radio

### 1. Clone & install NeedleDrop backend
```powershell
git clone https://github.com/Lodebek/NeedleDrop.git
cd NeedleDrop

python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Install Electron desktop deck
```powershell
cd desktop
npm install
cd ..
```

### 3. Download the offline Vosk wake-word model (optional, recommended)
Download `vosk-model-small-en-us-0.15` from [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) and extract it to:
```
data/vosk-model-small-en-us-0.15/
```

### 4. Index your local music library (strictly read-only)
```powershell
# Pass 1: Extract tags & stream info into data/library.db
.venv\Scripts\python.exe -m indexer.scan_metadata --root "D:\Music"

# Pass 2: Compute CLAP sonic embeddings (resumable; Ctrl+C safe)
.venv\Scripts\python.exe -m indexer.embed_clap --download-only
.venv\Scripts\python.exe -m indexer.embed_clap --local-only

# Optional health & duplicate report
.venv\Scripts\python.exe -m indexer.report
```

### 5. Enable Endless Local AI Radio (optional, ACE-Step 1.5)
Install ACE-Step 1.5 in its **own isolated `.venv`** (avoids `transformers` version conflicts with NeedleDrop):
```powershell
git clone https://github.com/ACE-Music/ACE-Step-1.5 upstream/ACE-Step-1.5
cd upstream/ACE-Step-1.5
..\..\.venv\Scripts\uv.exe sync
```
Create `upstream/ACE-Step-1.5/.env`:
```env
ACESTEP_CONFIG_PATH=acestep-v15-turbo
ACESTEP_LM_MODEL_PATH=acestep-5Hz-lm-0.6B
ACESTEP_DEVICE=auto
ACESTEP_LM_BACKEND=vllm
ACESTEP_INIT_LLM=true
ACESTEP_OFFLOAD_TO_CPU=true
ACESTEP_BATCH_SIZE=1
ACESTEP_NO_INIT=true
```
*(If `nano-vllm` has issues on your GPU/driver, switch `ACESTEP_LM_BACKEND=pt`.)*

### 6. Launch NeedleDrop
Double-click **`start_needledrop.bat`** (starts Ollama, the FastAPI backend bound to `127.0.0.1:8787` with `--no-access-log`, and the desktop deck; ACE-Step 1.5 auto-starts on demand when you Riff/Generate and auto-sleeps when idle).

Click **`KEYS`** on the deck to bind any keyboard or media key.

### 7. Remote Phone / Car Streaming (Optional)
NeedleDrop binds strictly to `127.0.0.1:8787` so it sits cleanly behind a zero-port-forwarding HTTPS tunnel such as **Tailscale Serve/Funnel** or **Cloudflare Tunnel**:

1. Expose `http://127.0.0.1:8787` on HTTPS (example using Tailscale):
   ```powershell
   # Private tailnet-only (devices signed into your Tailscale account):
   tailscale serve --bg --https=8443 http://127.0.0.1:8787
   # Or public HTTPS (no phone VPN app needed; protected by QR pairing + auth):
   tailscale funnel --bg --https=8443 http://127.0.0.1:8787
   ```
2. Set your external base URL in a gitignored `.env` file in the repo root:
   ```env
   NEEDLEDROP_REMOTE_URL=https://your-host.example.com:8443
   ```
   *(Optionally add `NEEDLEDROP_ALLOWED_USERS=you@example.com` if using Tailscale identity headers.)*
3. Click **`PHONE`** on the desktop deck to display a single-use 15-minute QR code (or copy the invite link). Scan it once on your phone to stay signed in for 30 days—and optionally use Chrome's menu (**Install app / Add to Home screen**) to install **`NeedleDrop`**.

To verify memory and CPU budgets anytime:
```powershell
.venv\Scripts\python.exe scripts/check_footprint.py --require-acestep-asleep
```

### 8. Optional Private Amazon Alexa Skill (Development Mode)
Because personal music libraries cannot become Amazon's native default music provider without a commercial Music Skill API partnership, NeedleDrop supports a **private self-hosted Custom `AudioPlayer` skill** in **Development Mode** (`$0`, no certification or store submission required; stays active on every Echo signed into your own Amazon account):

1. Expose `/alexa` on **HTTPS port `443`** with a CA-trusted certificate (Amazon rejects custom ports like `:8443`). Example using Tailscale Funnel:
   ```powershell
   tailscale funnel --bg --https=443 --set-path=/alexa http://127.0.0.1:8787/alexa
   ```
2. In the [Alexa Developer Console](https://developer.amazon.com/alexa/console/ask), click **Create Skill** → name it `NeedleDrop` → **Other** → **Custom** → **Provision your own** → **Start from Scratch**.
3. Under **Interfaces**, toggle **Audio Player** **ON** and save.
4. Under **Interaction Model → JSON Editor**, drag-and-drop [docs/alexa_interaction_model.json](docs/alexa_interaction_model.json), then click **Save** → **Build skill**.
5. Under **Endpoint**, choose **HTTPS**, set **Default Region** to `https://your-host.example.com/alexa/webhook`, select *"My development endpoint has a certificate from a trusted certificate authority"*, and save.
6. Add your private Skill ID to your gitignored `.env` and restart NeedleDrop:
   ```env
   NEEDLEDROP_ALEXA_SKILL_ID=amzn1.ask.skill.<your-skill-id>
   ```
7. On the **Test** tab, switch testing from **Off** → **Development**, then say **"Alexa, open needle drop"** (or **"Alexa, tell needle drop to play ..."**). Each Echo device gets its own isolated queue, artist lock, mood, and Vibe Memory automatically.

---

## Example Commands (Voice or Text)

- *"Play All Along the Watchtower."* (fuzzy title matching recovers offline speech mishearings)
- *"Play me some 90s Cake — the stuff I would have heard on the radio."*
- *"Lock Jethro Tull."* / *"Unlock artist."* (locks without cutting off the current song)
- *"Gym mood."* / *"Freeform."* (instant fast-path switching with remembered vibes)
- *"Give me the studio version."*
- *"Bridge Yes to Miles Davis."*
- *"Riff on this track."* (queues a copyright-clean AI variation right after the current song)
- *"Hey DJ, generate me some coffee house jazz."*
- *"Keep this"* / *"Trash this"* (on AI-generated tracks)
- *"Hey DJ, stop generating"* (returns cleanly to your local library)
- *"Skip"* / *"Nope"* / *"Pause"* / *"Star"*

---

## Privacy & Read-Only Guarantee

- All audio indexing, voice recognition, wake-word detection, LLM routing, and AI music generation run **100% locally** by default (optional OpenRouter support is disabled unless `OPENROUTER_API_KEY` is explicitly set).
- NeedleDrop **never** writes to, renames, or deletes files inside your music library folder.
- `data/`, `upstream/`, `.env`, databases, session state, transcode cache, playback logs, and generated audio are excluded via `.gitignore`.

---

## License & Attribution

NeedleDrop is licensed under the **MIT License** — see [LICENSE](LICENSE).
See [ATTRIBUTION.md](ATTRIBUTION.md) for full dependency and model licensing (including `tinytag` MIT for read-only metadata scanning, `laion/larger_clap_music` Apache-2.0, `Vosk` Apache-2.0, and `ACE-Step 1.5` MIT).

*Winamp is a trademark of Nullsoft; NeedleDrop is an original clean-room interface homage and contains no Winamp assets or code.*

## About

Built by [John Van Straalen](https://www.linkedin.com/in/john-van-straalen-6b16b65/) at
[Lodebek Computer Services LLC](https://lodebek.com). Twenty-five years shipping software: two decades in QA,
product management since 2020, and AI delivery for paying clients since 2024.

Want a tool like this built for your team? Get in touch at [lodebek.com](https://lodebek.com) or browse more shipped work at [lodebek.com/work](https://lodebek.com/work/).
