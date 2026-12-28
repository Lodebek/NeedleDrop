# Attribution & Licensing

NeedleDrop itself is released under the **MIT License** (see [LICENSE](LICENSE)). Below are the runtime dependencies, models, and optional local sidecars used by NeedleDrop.

## Runtime Dependencies & Models

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **ACE-Step 1.5** (`v1.5.0`) | https://github.com/ACE-Music/ACE-Step-1.5 | **MIT** | Optional local AI radio sidecar (`127.0.0.1:8001`, isolated `.venv`). Check Hugging Face model cards before redistributing weights. |
| **`laion/larger_clap_music`** | https://huggingface.co/laion/larger_clap_music | **Apache-2.0** | 512-dim audio/text embeddings for sonic search, vibe steering, and bridges. |
| **Vosk** (`vosk-model-small-en-us-0.15`) | https://alphacephei.com/vosk/ | **Apache-2.0** | 100% offline `"Hey DJ"` / `"Hey NeedleDrop"` wake-word listener (`server/wakeword.py`). |
| **faster-whisper** | https://github.com/SYSTRAN/faster-whisper | **MIT** | Local CPU int8 speech-to-text dictation (`server/voice.py`). |
| **FastAPI** | https://github.com/fastapi/fastapi | **MIT** | Local HTTP/WebSocket backend (`server/app.py`, port `8787`). |
| **Uvicorn** | https://github.com/encode/uvicorn | **BSD-3-Clause** | ASGI server hosting the NeedleDrop backend. |
| **Electron** | https://github.com/electron/electron | **MIT** | Frameless desktop shell for the Winamp-inspired deck (`desktop/`). |
| **pycaw** | https://github.com/AndreMiras/pycaw | **MIT** | Windows WASAPI audio-session monitoring for auto-ducking (`server/ducking.py`). |
| **sounddevice** | https://github.com/spatialaudio/python-sounddevice | **MIT** | On-demand Windows microphone capture (`server/voice.py`, `server/wakeword.py`). |
| **PyAV (`av`)** | https://github.com/PyAV-Org/PyAV | **BSD-3-Clause** | Audio decoding/resampling in `indexer/embed_clap.py`, read-only metadata fallback in `indexer/scan_metadata.py`, read-only mobile 160 kbps MP3 transcoding in `server/transcode.py`, and phone voice upload decoding in `server/app.py` (bundles FFmpeg libs, no system `ffmpeg` needed). |
| **tinytag** | https://github.com/tinytag/tinytag | **MIT** | Read-only audio tag and stream property extraction in `indexer/scan_metadata.py`. |
| **segno** | https://github.com/heuer/segno | **BSD-3-Clause** | Pure-Python inline SVG QR code generation for single-use phone pairing. |
| **cryptography** | https://github.com/pyca/cryptography | **Apache-2.0 / BSD-3-Clause** | Amazon Alexa webhook X.509 certificate chain and RSA signature verification (`server/alexa.py`). |
| **Ollama** | https://ollama.com | **MIT** | Local LLM runtime powering `server/dj_brain.py` (default: `qwen2.5:3b`). |

## Inspiration & Design References

- **Winamp 2.9** *(Nullsoft trademark — no original assets or trademarks included; NeedleDrop is a clean-room HTML/CSS/JS homage).*
- **Webamp** (https://github.com/captbaritone/webamp, MIT) — inspiration for classic deck ergonomics.
- **NewAmp** (https://github.com/Evilander/newamp, MIT) — early reference; no NewAmp code, name, or logo is shipped.
- **AudioMuse-AI** (https://github.com/NeptuneHub/AudioMuse-AI, AGPL-3.0) — architectural inspiration only (sonic bridges & embeddings); zero AGPL-3.0 code is copied or linked.
