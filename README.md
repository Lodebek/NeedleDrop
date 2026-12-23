# NeedleDrop

**Winamp-inspired, hands-free desktop DJ for your local music library with AI-generated tracks to fit your mood when your music doesn't.**

NeedleDrop indexes the music you already own (strictly read-only), lives in a compact retro Winamp-style Windows deck, smoothly **auto-ducks** whenever YouTube, calls, or games play audio, listens locally for **"Hey DJ"** or any keyboard media key, and—when your library doesn't hit the spot—spins up **endless local AI radio** on your RTX GPU.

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
- **Studio-over-live & quality-first deduplication:** Automatically prefers FLAC over MP3 and studio recordings over random live bootlegs when you ask for a song (and listens if you ask for the live/acoustic version).
- **Natural-language DJ brain:** Runs locally via **Ollama (`qwen2.5:3b`)** (or optional OpenRouter). Handles era requests (*"90s Cake radio hits"*), version follow-ups (*"give me the studio version"*), and **sonic bridges** (*"bridge Yes to Miles Davis"*).
- **Skip-driven vibe compass:** No creepy webcam or email mood tracking. `<15s` skips push recommendations away; full listens and `★ STAR` pull them closer (`DRIFT` / `LOCK` / `EXPLORE` modes).
- **Windows WASAPI auto-ducking:** Detects active external audio sessions (`chrome.exe`, calls, games), fades NeedleDrop out and pauses automatically, then fades gently back in after a configurable quiet delay.
- **Hands-free control (feet on the desk):**
  - **Press-Any-Key Configurator:** Low-level Windows hook (`WH_KEYBOARD_LL`) captures dead keys and Logitech/media keys (e.g. `Media Select (Music)`, `Media Next`, `Media Play/Pause`).
  - **100% offline `"Hey DJ"` wake word:** Full-vocabulary Vosk listener with a rolling audio buffer for one-breath commands, automatically releasing the mic during calls or YouTube playback.
  - **Local Whisper dictation:** `faster-whisper` (`small.en`, CPU int8) fused with Vosk transcripts for accurate artist names.
  - **LAN Wi-Fi Phone Remote:** Open `http://<your-ip>:8787/remote` on your phone for giant Skip / Star / Play / DJ command buttons.
- **Endless Local AI Radio (ACE-Step 1.5 + `nano-vllm`):**
  - Say *"Hey DJ, generate me some coffee house jazz"* to launch an endless local station with a **Fast-Start ramp** (`45s` opener → `90s` → `120s`), automatically prefetching the next track in the background while the current one plays.
  - Swap tracks cleanly between genres (epoch-based cancellation discards stale jobs) or say *"stop generating"* / ask for any library artist to return to your local collection.
  - One-click **`★ KEEP AI`** saves favorites to `data/favorites/`; **`✕ TRASH AI`** deletes temp files and moves on.

---

## Real-World Performance (RTX 3060 12GB)

| Workload | Configuration | Measured Speed |
| :--- | :--- | :--- |
| **Library Indexing (Pass 2)** | `laion/larger_clap_music`, fp16 CUDA | **17,639 tracks in 26m 31s** (`11.1 tracks/s`, 0 errors) |
| **AI Radio — Warm 45s Opener** | ACE-Step 1.5 turbo + `0.6B` LM (`pt` backend) | `34.1s` |
| **AI Radio — Warm 45s Opener** | ACE-Step 1.5 turbo + `0.6B` LM (`nano-vllm`) | **`12.6s`** (**2.7× faster**) |
| **AI Radio — Warm 90s Track** | ACE-Step 1.5 turbo + `0.6B` LM (`nano-vllm`) | **`19.4s`** (**4.6× faster than real time**) |
| **CLAP Search / Whisper / Vosk** | CPU int8 / fp32 in-memory | **0 MB VRAM** (never fights AI generation) |

*Cold first track after starting ACE-Step 1.5 takes ~99s due to one-time model loading and `nano-vllm` CUDA graph compilation; every track after that is 12–19s.*

---

## Architecture

```mermaid
flowchart LR
    Deck["Electron Winamp-style Deck\n(desktop/)"] <-->|HTTP 206 / WS| API["FastAPI Backend (:8787)"]
    Phone["Wi-Fi Phone Remote\n(/remote)"] <-->|HTTP / WS| API
    API --> Sonic["CLAP Sonic Engine\n(CPU, 0 MB VRAM)"]
    API --> Brain["DJ Brain\n(Ollama qwen2.5:3b)"]
    API --> Duck["WASAPI Auto-Duck\n(pycaw)"]
    API --> Keys["WH_KEYBOARD_LL\nPress-Any-Key Hook"]
    API --> Voice["Vosk Wake Word +\nfaster-whisper small.en"]
    API --> Gen["AI Radio Manager\n(Fast-Start + Epoch Queue)"]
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
Double-click **`start_needledrop.bat`** (starts Ollama, ACE-Step 1.5 if installed, the FastAPI backend on `:8787`, and the desktop deck).

Click **`KEYS`** on the deck to bind any keyboard or media key.

---

## Example Commands (Voice or Text)

- *"Hey DJ, play me some 90s Cake — the stuff I would have heard on the radio."*
- *"Give me the studio version."*
- *"Bridge Yes to Miles Davis."*
- *"Hey DJ, generate me some coffee house jazz."*
- *"Keep this"* / *"Trash this"* (on AI-generated tracks)
- *"Hey DJ, stop generating"* (returns cleanly to your local library)
- *"Skip"* / *"Nope"* / *"Pause"* / *"Star"*

---

## Privacy & Read-Only Guarantee

- All audio indexing, voice recognition, wake-word detection, LLM routing, and AI music generation run **100% locally** by default (optional OpenRouter support is disabled unless `OPENROUTER_API_KEY` is explicitly set).
- NeedleDrop **never** writes to, renames, or deletes files inside your music library folder.
- `data/`, `upstream/`, `.env`, databases, and generated audio are excluded via `.gitignore`.

---

## License & Attribution

NeedleDrop is licensed under the **MIT License** — see [LICENSE](LICENSE).
See [ATTRIBUTION.md](ATTRIBUTION.md) for full dependency and model licensing (including `mutagen` GPL-2.0-or-later for read-only metadata scanning, `laion/larger_clap_music` Apache-2.0, `Vosk` Apache-2.0, and `ACE-Step 1.5` MIT).

*Winamp is a trademark of Nullsoft; NeedleDrop is an original clean-room interface homage and contains no Winamp assets or code.*
