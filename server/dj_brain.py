"""Intelligent local DJ brain (Ollama qwen2.5:3b / optional OpenRouter / library-aware heuristic fallback)."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

OLLAMA_URL = os.environ.get("NEEDLEDROP_OLLAMA_URL") or os.environ.get("AMBIANCE_OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
OLLAMA_MODEL = os.environ.get("NEEDLEDROP_OLLAMA_MODEL") or os.environ.get("AMBIANCE_OLLAMA_MODEL", "qwen2.5:3b")

# Common single words that happen to be band names in a large library; require explicit intent cues or capitalization
AMBIGUOUS_ARTISTS = {
    "yes", "war", "cake", "rush", "love", "air", "bread", "america", "europe",
    "asia", "boston", "chicago", "kansas", "heart", "poison", "cream", "queen",
    "prince", "sting", "train", "blur", "bush", "live", "hole", "tool", "muse",
    "ride", "free", "traffic", "them", "wire", "low", "can", "neu", "suede",
    "oasis", "pulp", "cars", "jam", "police", "who", "the", "a", "in", "on", "me",
}

DECADE_RE = re.compile(r"\b(19[4-9]0s|20[0-2]0s|['’]?(?:40|50|60|70|80|90)s)\b", re.IGNORECASE)
STOP_GEN_RE = re.compile(
    r"\b(?:stop\s+generat\w*|quit\s+generat\w*|cancel\s+generat\w*|end\s+(?:the\s+)?ai|"
    r"stop\s+(?:the\s+)?ai|back\s+to\s+(?:my\s+)?(?:library|music|plex))\b",
    re.IGNORECASE,
)
GEN_RE = re.compile(
    r"\b(?:generate|compose|synthesize|create\s+(?:me\s+)?(?:a|some)|make\s+me\s+(?:a|some)|"
    r"build\s+me\s+(?:a|some)\s+(?:track|tracks|song|songs|music|beat|beats|ambient|jazz|rock)|riff\s+me)\b",
    re.IGNORECASE,
)
RIFF_RE = re.compile(
    r"\b(?:riff\s+(?:on\s+)?(?:this|that|it|the\s+current)(?:\s+(?:track|song|tune|vibe))?|"
    r"riff\s+(?:this|ai|music|me|it)|"
    r"(?:generate|make|create|build|compose|jam)\s+(?:me\s+)?(?:something|a\s+track|tracks|music|one)\s+"
    r"(?:like\s+(?:this|what(?:'s|\s+is)\s+playing)|based\s+on\s+(?:this|what\s+we(?:'ve|\s+have)\s+been\s+listening\s+to)))\b|"
    r"^\s*riff\s*[.!?]*\s*$",
    re.IGNORECASE,
)
AFTER_CURRENT_RE = re.compile(
    r"\b(?:after\s+(?:this|the\s+current)(?:\s+(?:track|song|one))?|up\s+next|next\s+track|queue\s+(?:it\s+)?up)\b",
    re.IGNORECASE,
)
VOCALS_RE = re.compile(r"\b(?:vocals?|singing|lyrics?|sung|singer)\b", re.IGNORECASE)
DURATION_SEC_RE = re.compile(r"\b(\d{2,3})\s*(?:sec|secs|second|seconds|s)\b", re.IGNORECASE)
DURATION_MIN_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:min|mins|minute|minutes)\b", re.IGNORECASE)
UNLOCK_ARTIST_RE = re.compile(
    r"\b(?:unlock(?:\s+(?:the\s+|this\s+|current\s+)?artist|\s+.+)?|stop\s+locking|clear\s+(?:the\s+)?lock|free\s+drift)\b",
    re.IGNORECASE,
)
LOCK_ARTIST_RE = re.compile(
    r"\b(?:lock(?:\s+(?:on|to|in))?\s+(?:(?:this|the|current)\s+artist|.+)|"
    r"stay\s+on\s+(?:this\s+artist|.+)|only\s+play\s+.+|keep\s+playing\s+.+)\b",
    re.IGNORECASE,
)
FAST_MOOD_MAP = {
    "gym": "gym",
    "workout": "gym",
    "work out": "gym",
    "driving": "driving",
    "drive": "driving",
    "car": "driving",
    "morning": "morning",
    "focus": "focus",
    "study": "focus",
    "work": "focus",
    "chill": "chill",
    "relax": "chill",
    "upbeat": "upbeat",
    "party": "upbeat",
    "happy": "upbeat",
    "acoustic": "acoustic",
    "late night": "late_night",
    "latenight": "late_night",
}
FAST_CONTROL_MAP = {
    "pause": "pause",
    "stop the music": "pause",
    "hold on": "pause",
    "resume": "resume",
    "unpause": "resume",
    "play": "resume",
    "skip": "skip",
    "next": "skip",
    "next song": "skip",
    "next track": "skip",
    "nope": "skip",
    "star": "star",
    "keep this": "star",
    "save this": "star",
}
FAST_FREEFORM_PHRASES = {
    "freeform", "free form", "random", "shuffle", "shuffle everything",
    "clear mood", "no mood", "exit mood", "stop mood", "surprise me", "anything",
}
_COMPLEX_QUALIFIERS = {
    "hit", "hits", "radio", "best", "like", "similar", "album", "live",
    "acoustic", "studio", "version", "song", "called", "named", "except",
    "without", "mix", "versus", "vs", "bridge", "segue", "to", "into",
}
_FILLER_WORDS = {
    "hey", "dj", "needledrop", "please", "play", "put", "on", "give", "me",
    "some", "more", "music", "by", "songs", "tracks", "stuff", "the", "a",
    "of", "from", "band", "artist", "ok", "okay", "can", "you",
}


def _make_fast_plan(raw: str, intent: str, **overrides: Any) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "engine": "fastpath",
        "intent": intent,
        "version_preference": "studio",
        "artists": [],
        "det_artists": [],
        "related_artists": [],
        "preferred_tracks": [],
        "preferred_albums": [],
        "bridge_from": None,
        "bridge_to": None,
        "year_min": None,
        "year_max": None,
        "sonic_descriptor": raw,
        "gen_prompt": None,
        "gen_title": None,
        "instrumental": True,
        "duration_sec": 90,
        "explicit_duration": False,
        "after_current": False,
        "mood": None,
        "explanation": "",
        "raw": raw,
    }
    plan.update(overrides)
    return plan

SYSTEM_PROMPT = """You are a deeply knowledgeable musicologist and radio DJ translating a listener's natural speech into a structured JSON playback plan for their LOCAL music library or local AI music generator.

Always return ONLY a single valid JSON object with these exact keys:
{
  "intent": "play" | "generate" | "stop_generate" | "bridge" | "skip" | "pause" | "resume" | "star" | "ignore",
  "version_preference": "studio" | "live" | "acoustic" | "any",
  "artists": ["Primary Artist Name", ...],
  "related_artists": ["6 to 10 closely related artists from the same era/radio scene"],
  "preferred_tracks": ["4 to 8 iconic/radio-hit song titles matching the request"],
  "preferred_albums": ["1 to 4 defining album titles matching the request"],
  "bridge_from": null or "Artist or track",
  "bridge_to": null or "Artist or track",
  "year_min": null or integer year (e.g. 1990),
  "year_max": null or integer year (e.g. 2001),
  "sonic_descriptor": "12-20 word pure acoustic description (instruments, era, groove, tempo, energy, vocal style) for audio retrieval",
  "gen_prompt": "20-35 word copyright-clean acoustic/instrumentation/BPM/mood caption for local AI music generation (null if intent is not generate)",
  "gen_title": "Short 2-5 word display title (e.g. 'Coffee House Jazz', null if intent is not generate)",
  "after_current": false,
  "instrumental": true,
  "duration_sec": 90,
  "explanation": "One short, friendly sentence summarizing your pick"
}

Rules:
- Default version_preference to "studio" unless the listener explicitly asks for "live" or "acoustic".
- Voice transcripts come from offline speech recognition and may contain minor phonetic mishearings of song titles or artists (e.g. "works tower" -> "Watchtower"). Silently correct obvious song/artist mishearings, using the local library track/artist hints when provided.
- When the listener asks for a specific song title without naming an artist (e.g. "play All Along the Watchtower"), put the exact song title in preferred_tracks and the most iconic performer(s) in artists (preferring artists listed in the library track hints if provided). Never guess an unrelated artist.
- If the listener asks to "riff on this track" or "generate something like what's playing", return intent "generate", after_current: true, artists: [], related_artists: [], gen_title: "Riff: <short title>", and write a rich 25-40 word COPYRIGHT-CLEAN acoustic/instrumentation/BPM/era/groove gen_prompt capturing the sonic essence of the currently playing track (WITHOUT copying copyrighted artist or song names!).
- If the listener asks to "generate", "create", "make me some", "build me tracks", "compose", or "riff" music, return intent "generate", set artists to [], set related_artists to [], set instrumental to true unless vocals/singing/lyrics are explicitly requested, set duration_sec (default 90, clamped 30..240), and write a rich 20-35 word copyright-clean gen_prompt describing instruments, groove, mood, production texture, and BPM (WITHOUT echoing "generate me some" or copyrighted artist/song names).
- Example of generate: "Generate me some coffee house jazz" -> intent: "generate", artists: [], related_artists: [], gen_title: "Coffee House Jazz", gen_prompt: "warm intimate acoustic coffee house jazz trio, upright walking bass, brushed snare drums, mellow Fender Rhodes electric piano chords, relaxed 92 BPM swing, cozy late afternoon ambiance", instrumental: true, duration_sec: 90.
- If the listener says "stop generating", "end the AI", "stop the AI", or "back to my library", return intent "stop_generate", artists: [], related_artists: [].
- If the user says "keep this" or "save this", return intent "star". If the user says "trash this" or "delete this", return intent "skip".
- If the user asks for an artist's "radio hits", "90s stuff", or "what I would have heard on the radio", put their BIGGEST radio singles in preferred_tracks and set year_min/year_max to that era!
- If the user asks for an artist's "radio hits" or a specific decade, put that artist in artists, their biggest singles in preferred_tracks, their defining albums in preferred_albums, related artists from that same scene in related_artists, and set year_min/year_max to that era.
- For a genre/mood request with NO specific artist (e.g., "play coffee house jazz"), return artists: [], preferred_tracks: [], preferred_albums: [], year_min: null, year_max: null, related_artists matching THAT genre, and a rich 12-20 word sonic_descriptor. Never copy artist, track, or album names from prompt examples into unrelated requests.
- CRITICAL: If the listener's words are NOT about music, artists, genres, moods, or playback control (for example, dictating code/emails/notes to another app, talking about devices/windows/apps, or talking to someone else in the room), return intent "ignore" with a short explanation and do NOT play music!
- Example of ignore: "Determine which device and the whole sequence is the one that starts." -> intent: "ignore", artists: [], preferred_tracks: [], explanation: "Ignored non-music speech."
- Example of ignore: "Resumed, starting a new one, like it's now doing again. I did not say the magic words." -> intent: "ignore", artists: [], preferred_tracks: [], explanation: "Ignored non-music speech."
- CRITICAL: intent "skip" is ONLY for short bare rejections like "skip", "next", "nope", "trash this", "delete this", "not feeling this" with NO replacement request!
- NEVER return intent "skip" if the listener asks for a different version ("I didn't want the live version, give me the studio version"), a different song, or a different artist! In that case return intent "play" with the requested version_preference ("studio" / "live" / "acoustic"), keeping the currently playing artist and core song title in preferred_tracks.
- If the user says "bridge X to Y" or "segue from X to Y", set intent to "bridge", bridge_from="X", bridge_to="Y".
- If the user says "pause" / "hold on" / "stop the music", set intent to "pause".
- Never invent garbage artists. Keep sonic_descriptor focused purely on sound, instruments, era, and mood."""


def detect_decades(text: str) -> tuple[int | None, int | None]:
    matches = DECADE_RE.findall(text)
    if not matches:
        return None, None
    years: list[tuple[int, int]] = []
    for raw in matches:
        s = raw.lower().lstrip("'’").rstrip("s")
        val = int(s)
        if val < 100:
            val += 1900 if val >= 40 else 2000
        years.append((val, val + 9))
    return min(y[0] for y in years), max(y[1] for y in years)


def detect_library_artists(text: str, known_artists: list[str]) -> list[str]:
    """Find library artist names mentioned as whole words/phrases inside natural speech."""
    if not text or not known_artists:
        return []
    low = text.lower()
    # Quick stop for ultra-short generic phrases
    found: list[tuple[int, str]] = []
    for artist in known_artists:
        alow = artist.lower().strip()
        if len(alow) < 3 or alow in {"the", "and", "various artists", "unknown", "(unknown artist)"}:
            continue
        if alow not in low:
            continue
        # Require whole-word boundaries
        if not re.search(rf"(?<![a-z0-9]){re.escape(alow)}(?![a-z0-9])", low):
            continue
        # For ambiguous single English words (e.g., "cake", "yes", "free", "cars", "love"),
        # require either capitalization in original text or explicit cue phrase nearby
        if alow in AMBIGUOUS_ARTISTS:
            cap_hit = bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(artist)}(?![A-Za-z0-9])", text))
            cue_hit = bool(
                re.search(
                    rf"\b(?:some|play|put on|by|like|heard|more|bridge|from|to|artist|band)\s+"
                    rf"(?:(?:the|classic|old|early|late|good|great|studio|live|acoustic|19[4-9]0s|20[0-2]0s|['’]?(?:40|50|60|70|80|90)s)\s+){{0,2}}"
                    rf"{re.escape(alow)}(?![a-z0-9])",
                    low,
                )
                or re.search(
                    rf"(?<![a-z0-9]){re.escape(alow)}\s+(?:radio|hits|songs|tracks|albums?|music|band)\b",
                    low,
                )
            )
            if not (cap_hit or cue_hit):
                continue
        found.append((len(alow), artist))

    # Prefer longer, more specific matches and suppress substrings (e.g. "Miles" vs "Miles Davis")
    found.sort(key=lambda pair: -pair[0])
    chosen: list[str] = []
    chosen_low: list[str] = []
    for _, name in found:
        nl = name.lower()
        if any(nl in prev for prev in chosen_low):
            continue
        chosen.append(name)
        chosen_low.append(nl)
        if len(chosen) >= 4:
            break
    return chosen


def _call_openrouter(user_msg: str) -> dict[str, Any] | None:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.environ.get("NEEDLEDROP_OPENROUTER_MODEL") or os.environ.get("AMBIANCE_OPENROUTER_MODEL", "google/gemini-2.0-flash-001")
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
            "max_tokens": 350,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8787",
            "X-Title": "NeedleDrop",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)
    except Exception:  # noqa: BLE001
        return None


def _call_ollama(user_msg: str) -> tuple[dict[str, Any] | None, str]:
    body = json.dumps(
        {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "format": "json",
            "stream": False,
            "keep_alive": "5m",
            "options": {"temperature": 0.2, "num_predict": 450, "num_ctx": 2048},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=35.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            content = data.get("message", {}).get("content", "")
            return json.loads(content), f"ollama:{OLLAMA_MODEL}"
    except Exception:  # noqa: BLE001
        return None, "heuristic"


def _str_list(val: Any) -> list[str]:
    if not isinstance(val, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in val:
        s = str(item or "").strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def _opt_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        n = int(val)
        return n if 1900 <= n <= 2035 else None
    except (TypeError, ValueError):
        return None


def _recover_unique_last_token_artists(text: str, known_artists: list[str]) -> list[str]:
    """Recover a multi-word band name when Whisper drops the first word (e.g. 'Tull' -> 'Jethro Tull')."""
    if not text or not known_artists:
        return []
    tokens = {t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) >= 4}
    skip = {
        "play", "some", "that", "this", "what", "with", "from", "into", "like",
        "want", "give", "hear", "heard", "song", "track", "music", "rock", "jazz",
        "blues", "folk", "funk", "soul", "live", "studio", "version", "album",
        "radio", "time", "more", "next", "skip", "pause", "stop", "back", "love",
        "the", "and", "band", "artist", "something", "nothing", "anything", "good",
        "great", "best", "hits", "1970s", "1980s", "1990s", "2000s", "tapes",
        "house", "coffee", "metal", "country", "classical", "ambient", "acoustic",
        "electric", "dance", "disco", "techno", "indie", "punk", "reggae", "synth",
        "space", "piano", "guitar", "drums", "night", "morning", "chill", "focus",
        "study", "work", "sleep", "rain", "wind", "fire", "water", "light", "dark",
        "dream", "dreams", "world", "heart", "mind", "sound", "sounds", "voice",
        "generate", "make", "create", "build", "compose", "riff", "write", "keep",
        "save", "trash", "delete", "mood", "vibe", "mode", "playlist", "mix",
        "workout", "driving", "drive", "upbeat", "party", "happy", "relax",
        "study", "late", "lock", "unlock", "clear", "switch", "playing",
        "freeform", "random", "shuffle", "surprise",
    }
    candidates = tokens - skip
    if not candidates:
        return []
    recovered: list[str] = []
    for tok in sorted(candidates, key=len, reverse=True):
        hits = []
        for artist in known_artists:
            parts = [p for p in re.split(r"[^a-z0-9]+", artist.lower()) if p]
            if len(parts) >= 2 and parts[-1] == tok:
                hits.append(artist)
        # Only recover when the surname/last word uniquely identifies ONE artist in the library
        if len(hits) == 1 and hits[0] not in recovered:
            recovered.append(hits[0])
    return recovered[:2]


def interpret_request(
    text: str,
    known_artists: list[str],
    now_playing: dict[str, Any] | None = None,
    alt_text: str | None = None,
    title_hints: list[str] | None = None,
) -> dict[str, Any]:
    """Turn conversational text/voice dictation into a structured DJ playback plan."""
    raw = (text or "").strip()
    alt = (alt_text or "").strip()
    combined = f"{raw} {alt}".strip()
    is_stop_gen = bool(STOP_GEN_RE.search(combined))
    is_riff_req = (not is_stop_gen) and bool(RIFF_RE.search(combined))
    is_gen_req = (not is_stop_gen) and (is_riff_req or bool(GEN_RE.search(combined)))

    if is_stop_gen or is_gen_req:
        det_artists: list[str] = []
    else:
        det_artists = detect_library_artists(raw, known_artists)
        if alt:
            for a in detect_library_artists(alt, known_artists):
                if a.lower() not in {x.lower() for x in det_artists}:
                    det_artists.append(a)
        if not det_artists:
            det_artists = _recover_unique_last_token_artists(combined, known_artists)
    det_ymin, det_ymax = detect_decades(combined)

    # Deterministic fast-paths (< 2 ms, skip Ollama completely)
    norm_cmd = re.sub(r"[^a-z0-9\s]", " ", raw.lower())
    norm_cmd = re.sub(r"\s+", " ", norm_cmd).strip()
    stripped_cmd = re.sub(r"^(?:hey\s+(?:dj|needledrop)|ok\s+dj|okay\s+dj)\s+", "", norm_cmd).strip()

    if is_stop_gen:
        return _make_fast_plan(
            raw,
            "stop_generate",
            explanation="Stopped AI Radio — switching back to your local library.",
        )

    if UNLOCK_ARTIST_RE.search(combined):
        return _make_fast_plan(
            raw,
            "unlock_artist",
            explanation="Artist lock cleared — drifting freely again.",
        )

    if not is_gen_req and LOCK_ARTIST_RE.search(combined):
        target_artist: str | None = None
        if det_artists:
            target_artist = det_artists[0]
        elif now_playing and not now_playing.get("is_generated") and now_playing.get("artist"):
            target_artist = str(now_playing.get("artist")).strip() or None
        if target_artist:
            return _make_fast_plan(
                raw,
                "lock_artist",
                artists=[target_artist],
                det_artists=det_artists or [target_artist],
                explanation=f"Locked strictly to {target_artist}.",
            )

    if not det_artists and not title_hints and stripped_cmd in FAST_CONTROL_MAP:
        act = FAST_CONTROL_MAP[stripped_cmd]
        return _make_fast_plan(raw, act, explanation=f"Heard '{raw}' → {act}.")

    if not is_gen_req and not det_artists and not title_hints:
        ff_stripped = re.sub(
            r"\b(?:play|some|music|mode|switch|to|back|go|me|a|the|please|put|on)\b",
            " ",
            stripped_cmd,
        )
        ff_stripped = re.sub(r"\s+", " ", ff_stripped).strip()
        if ff_stripped in FAST_FREEFORM_PHRASES:
            return _make_fast_plan(
                raw,
                "freeform",
                explanation="Switching to Freeform drift across your whole library.",
            )
        mood_stripped = re.sub(
            r"\b(?:play|put|on|give|me|some|mood|music|vibe|mix|playlist|mode|the|a|for|into|to|switch|go)\b",
            " ",
            stripped_cmd,
        )
        mood_stripped = re.sub(r"\s+", " ", mood_stripped).strip()
        if mood_stripped in FAST_MOOD_MAP:
            mkey = FAST_MOOD_MAP[mood_stripped]
            nice_mood = mkey.replace("_", " ").title()
            return _make_fast_plan(
                raw,
                "mood",
                mood=mkey,
                explanation=f"Playing {nice_mood} mood.",
            )

    if not is_gen_req and det_artists and not title_hints:
        leftover_text = norm_cmd
        # Reject bridge/segue or complex qualifiers so they still go through Ollama
        cmd_words = set(leftover_text.split())
        if not (cmd_words & _COMPLEX_QUALIFIERS):
            for da in det_artists:
                da_norm = re.sub(r"[^a-z0-9\s]", " ", da.lower())
                da_norm = re.sub(r"\s+", " ", da_norm).strip()
                if da_norm:
                    leftover_text = re.sub(rf"(?<![a-z0-9]){re.escape(da_norm)}(?![a-z0-9])", " ", leftover_text)
            leftover_text = DECADE_RE.sub(" ", leftover_text)
            leftover_tokens = [w for w in leftover_text.split() if w and w not in _FILLER_WORDS]
            if not leftover_tokens:
                return _make_fast_plan(
                    raw,
                    "play",
                    artists=det_artists,
                    det_artists=det_artists,
                    year_min=det_ymin,
                    year_max=det_ymax,
                    explanation=f"Playing {', '.join(det_artists)}.",
                )

    np_desc = ""
    if now_playing and now_playing.get("title"):
        np_extra = ", ".join(
            part for part in [
                str(now_playing.get("year") or "").strip(),
                str(now_playing.get("genre") or "").strip(),
                f"album: {now_playing.get('album')}" if now_playing.get("album") else "",
            ]
            if part
        )
        suffix = f" ({np_extra})" if np_extra else ""
        np_desc = f"\nCurrently playing: {now_playing.get('artist', '')} — {now_playing.get('title', '')}{suffix}"

    alt_desc = f"\nAlternate speech transcript (Vosk): \"{alt}\"" if alt else ""
    hint_desc = f"\nMatching artists found in user's local library: {', '.join(det_artists)}" if det_artists else ""
    title_desc = f"\nMatching tracks found in user's local library: {'; '.join(title_hints)}" if title_hints else ""
    era_desc = f"\nDecade hint detected: {det_ymin}-{det_ymax}" if det_ymin else ""
    user_msg = f"Listener said: \"{raw}\"{alt_desc}{hint_desc}{title_desc}{era_desc}{np_desc}"

    engine = "heuristic"
    parsed = _call_openrouter(user_msg)
    if parsed is not None:
        engine = "openrouter"
    else:
        parsed, engine = _call_ollama(user_msg)

    if not isinstance(parsed, dict):
        parsed = {}

    intent = str(parsed.get("intent") or "play").strip().lower()
    if intent not in {"play", "generate", "stop_generate", "bridge", "skip", "pause", "resume", "star", "ignore"}:
        intent = "play"
    if is_stop_gen:
        intent = "stop_generate"
    elif is_gen_req:
        intent = "generate"

    # Detect explicit version preference deterministically
    low = raw.lower()
    det_version: str | None = None
    if re.search(r"\b(?:studio\s+version|studio\s+recording|original\s+version|album\s+version|not\s+(?:the\s+)?live|don't\s+want\s+(?:the\s+)?live|didn't\s+want\s+(?:the\s+)?live|no\s+live)\b", low):
        det_version = "studio"
    elif re.search(r"\b(?:acoustic\s+version|play\s+(?:the\s+)?acoustic|unplugged\s+version)\b", low):
        det_version = "acoustic"
    elif re.search(r"\b(?:live\s+version|concert\s+version|play\s+(?:it\s+)?live)\b", low):
        det_version = "live"

    version_pref = str(parsed.get("version_preference") or "studio").strip().lower()
    if version_pref not in {"studio", "live", "acoustic", "any"}:
        version_pref = "studio"
    if det_version is not None:
        version_pref = det_version

    # Merge deterministic artist matches cleanly (never lose a real library artist the user named!)
    artists = _str_list(parsed.get("artists"))
    for da in det_artists:
        if da.lower() not in {a.lower() for a in artists}:
            artists.append(da)

    preferred_tracks = _str_list(parsed.get("preferred_tracks"))

    # Strict guard: never treat a refinement/replacement request as a bare "skip"
    replacement_cues = (
        "studio", "live", "acoustic", "version", "instead", "play", "give me",
        "how about", "put on", "original", "album", "different",
    )
    if intent == "skip" and (det_version is not None or det_artists or any(c in low for c in replacement_cues)):
        intent = "play"

    # Follow-up version refinement against currently playing track (e.g. "give me the studio version")
    if det_version is not None and now_playing and now_playing.get("title"):
        np_artist = str(now_playing.get("artist") or "").strip()
        np_title = str(now_playing.get("title") or "").strip()
        core_title = re.sub(r"\s*[\(\[].*?[\)\]]\s*", " ", np_title).replace("*", "").strip()
        if intent == "skip":
            intent = "play"
        # Inherit current artist/title if the listener didn't repeat them
        if not det_artists and np_artist:
            if np_artist.lower() not in {a.lower() for a in artists}:
                artists.insert(0, np_artist)
            if core_title and core_title.lower() not in {t.lower() for t in preferred_tracks}:
                preferred_tracks.insert(0, core_title)

    # Heuristic bridge catch if LLM was offline
    if intent == "play":
        bm = re.match(r"^\s*(?:hey\s+dj[,\s]+)?(?:bridge|path|segue|from)\s+(.+?)\s+(?:to|into|->)\s+(.+?)\s*$", raw, re.IGNORECASE)
        if bm:
            intent = "bridge"
            parsed["bridge_from"] = bm.group(1).strip()
            parsed["bridge_to"] = bm.group(2).strip()

    year_min = _opt_int(parsed.get("year_min"))
    year_max = _opt_int(parsed.get("year_max"))
    if year_min is None and det_ymin is not None:
        year_min = det_ymin
    if year_max is None and det_ymax is not None:
        year_max = det_ymax

    sonic_desc = str(parsed.get("sonic_descriptor") or raw).strip() or raw
    explanation = str(parsed.get("explanation") or "").strip()

    gen_prompt: str | None = None
    gen_title: str | None = None
    instrumental = True
    duration_sec = 90
    explicit_duration = False
    after_current = False
    if intent == "generate":
        artists = []
        after_current = bool(is_riff_req or AFTER_CURRENT_RE.search(combined) or parsed.get("after_current") is True)
        raw_clean = re.sub(
            r"^\s*(?:hey\s+(?:dj|needledrop|ambiance|ambience)?[,\s]*|ok\s+dj[,\s]*|a\s+dj[,\s]*)?"
            r"(?:please\s+)?(?:generate|compose|synthesize|create|make|build|riff)\s+"
            r"(?:me\s+)?(?:a\s+|some\s+|tracks?\s+of\s+|music\s+of\s+)?",
            "",
            raw,
            flags=re.IGNORECASE,
        ).strip(" .,!?\"'")
        gen_prompt = str(parsed.get("gen_prompt") or "").strip()
        if gen_prompt:
            gen_prompt = re.sub(
                r"^\s*(?:generate|create|make|compose|synthesize|build|riff)\s+(?:me\s+)?(?:on\s+this(?:\s+track)?\s+|a\s+|some\s+)?",
                "",
                gen_prompt,
                flags=re.IGNORECASE,
            ).strip(" .,!?\"'")
            # Strip copyright-referencing clauses mentioning the currently playing artist/title
            if is_riff_req and now_playing:
                np_artist = str(now_playing.get("artist") or "").strip()
                np_title = re.sub(r"\s*[\(\[].*?[\)\]]\s*", " ", str(now_playing.get("title") or "")).strip()
                if np_artist or np_title:
                    gen_prompt = re.sub(
                        r",?\s*(?:reminiscent\s+of|inspired\s+by|in\s+the\s+style\s+of|like|similar\s+to)\s+[^,.]+",
                        "",
                        gen_prompt,
                        flags=re.IGNORECASE,
                    ).strip(" ,.")
                    for needle in (np_artist, np_title):
                        if len(needle) >= 3:
                            gen_prompt = re.sub(rf"\b{re.escape(needle)}(?:'s|’s)?\b", "", gen_prompt, flags=re.IGNORECASE)
                    gen_prompt = re.sub(r"\s*(?:of|by|like|from)\s*['\"‘’“”]\s*['\"‘’“”]", "", gen_prompt, flags=re.IGNORECASE)
                    gen_prompt = re.sub(r"['\"‘’“”]\s*['\"‘’“”]", "", gen_prompt)
                    gen_prompt = re.sub(r"\s{2,}", " ", gen_prompt).replace(" ,", ",").strip(" ,.")
        # Never pass literal "riff on this track" to ACE-Step if LLM fell back to heuristic
        if not gen_prompt or (is_riff_req and gen_prompt.lower().strip(" .!") in {"riff on this track", "riff this", "on this track", "this track", raw.lower().strip(" .!")}):
            if now_playing and now_playing.get("title"):
                g_bits = [
                    str(now_playing.get("genre") or "").strip(),
                    f"{now_playing.get('year')}s" if str(now_playing.get("year") or "").isdigit() and len(str(now_playing.get("year"))) == 4 else str(now_playing.get("year") or "").strip(),
                ]
                g_hint = " ".join(b for b in g_bits if b).strip()
                gen_prompt = (
                    f"{g_hint + ' ' if g_hint else ''}instrumental groove with rich organic instrumentation, "
                    "dynamic rhythm section, warm analog studio texture, evolving melodic lead, mid-tempo energy"
                )
            else:
                gen_prompt = sonic_desc if sonic_desc and sonic_desc != raw else (raw_clean or raw)
        gen_title = str(parsed.get("gen_title") or "").strip()
        if not gen_title:
            if is_riff_req and now_playing and now_playing.get("title"):
                core_np = re.sub(r"\s*[\(\[].*?[\)\]]\s*", " ", str(now_playing.get("title"))).strip()
                short_np = " ".join(core_np.split()[:3]) or str(now_playing.get("artist") or "Track")
                gen_title = f"Riff: {short_np}"
            else:
                words = (raw_clean or "AI Track").split()[:5]
                gen_title = " ".join(w.capitalize() for w in words) if words else "AI Track"
        # Respect explicit vocal requests; default instrumental=True otherwise
        if VOCALS_RE.search(low):
            instrumental = False
        elif isinstance(parsed.get("instrumental"), bool):
            instrumental = parsed["instrumental"]
        else:
            instrumental = True
        # Parse explicit duration if spoken, else LLM value, else 90s; clamp 30..240
        dur_val: int | None = None
        m_min = DURATION_MIN_RE.search(low)
        m_sec = DURATION_SEC_RE.search(low)
        if m_min:
            try:
                dur_val = int(round(float(m_min.group(1)) * 60))
                explicit_duration = True
            except ValueError:
                dur_val = None
        elif m_sec:
            try:
                dur_val = int(m_sec.group(1))
                explicit_duration = True
            except ValueError:
                dur_val = None
        if dur_val is None:
            try:
                dur_val = int(parsed.get("duration_sec")) if parsed.get("duration_sec") is not None else 90
            except (TypeError, ValueError):
                dur_val = 90
        duration_sec = max(30, min(240, dur_val))
        if not explanation:
            explanation = (
                f"Riffing up next: {gen_title} (generating while this track plays)..."
                if after_current
                else f"Starting AI Radio: {gen_title}..."
            )
    elif intent == "stop_generate":
        artists = []
        if not explanation:
            explanation = "Stopped AI Radio — switching back to your local library."

    return {
        "engine": engine,
        "intent": intent,
        "version_preference": version_pref,
        "artists": artists,
        "det_artists": det_artists,
        "related_artists": [] if intent in {"generate", "stop_generate"} else _str_list(parsed.get("related_artists")),
        "preferred_tracks": preferred_tracks,
        "preferred_albums": _str_list(parsed.get("preferred_albums")),
        "bridge_from": parsed.get("bridge_from") or None,
        "bridge_to": parsed.get("bridge_to") or None,
        "year_min": year_min,
        "year_max": year_max,
        "sonic_descriptor": sonic_desc,
        "gen_prompt": gen_prompt,
        "gen_title": gen_title,
        "instrumental": instrumental,
        "duration_sec": duration_sec,
        "explicit_duration": explicit_duration,
        "after_current": after_current,
        "mood": None,
        "explanation": explanation,
        "raw": raw,
    }
