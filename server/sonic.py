"""CPU-only CLAP sonic search, deduplication, skip-driven vibe steering, and DJ command engine."""

from __future__ import annotations

import difflib
import json
import os
import re
import threading
import urllib.request
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from indexer import DEFAULT_CLAP_MODEL
from indexer.db import connect_db
from server.dj_brain import interpret_request

EXT_RANK = {".flac": 3, ".wav": 2, ".alac": 2, ".aiff": 2, ".wv": 2, ".ape": 2, ".mp3": 1, ".m4a": 1, ".ogg": 1, ".opus": 1}

MOOD_PROFILES: dict[str, dict[str, Any]] = {
    "gym": {
        "label": "Gym",
        "caption": "high-energy workout anthem 130-150 BPM, heavy punchy drums, distorted electric guitar riffs, driving aggressive bass, loud pumping intensity",
        "seed_artists": (
            "AC/DC", "Metallica", "Rage Against the Machine", "Nirvana", "Beastie Boys",
            "Black Sabbath", "Van Halen", "Soundgarden", "Nine Inch Nails", "Ramones",
            "Public Enemy", "Red Hot Chili Peppers", "The Prodigy", "Audioslave",
            "The White Stripes", "The Clash", "Pearl Jam", "Led Zeppelin", "Aerosmith", "ZZ Top",
        ),
        "boost_genres": ("hard rock", "metal", "punk", "hip-hop", "hip hop", "rap", "grunge", "alt. rock", "alternative", "post-grunge", "electronic", "industrial", "dance"),
        "penalize_genres": ("classical", "classique", "ambient", "new age", "lounge", "jazz", "folk", "country", "soul", "r&b", "pop", "blues", "spoken", "comedy", "soundtrack", "easy listening"),
    },
    "driving": {
        "label": "Driving",
        "caption": "energetic mid-to-uptempo driving rock groove 110-128 BPM, punchy drums, steady electric bass, soaring guitars, open road momentum",
        "seed_artists": (
            "Tom Petty", "Fleetwood Mac", "Creedence Clearwater Revival", "The Rolling Stones",
            "Bruce Springsteen", "Dire Straits", "Eagles", "ZZ Top", "The Doors",
            "Led Zeppelin", "Jimi Hendrix", "Queen", "U2", "R.E.M.", "Talking Heads",
            "Steely Dan", "The Cars",
        ),
        "boost_genres": ("rock", "blues/rock", "hard rock", "indierock", "alt. rock", "progressive rock", "countryrock"),
        "penalize_genres": ("classical", "classique", "ambient", "lounge", "new age", "spoken", "comedy", "soundtrack"),
    },
    "morning": {
        "label": "Morning",
        "caption": "bright uplifting morning groove 105-122 BPM, major-key melody, crisp acoustic guitar, warm soul vocals, optimistic momentum",
        "seed_artists": (
            "Jack Johnson", "The Beatles", "Simon & Garfunkel", "Cat Stevens", "Van Morrison",
            "Stevie Wonder", "Marvin Gaye", "Bill Withers", "Bob Marley", "Paul Simon",
            "Fleetwood Mac", "Norah Jones", "Vampire Weekend", "James Taylor",
        ),
        "boost_genres": ("soul", "funk/soul", "reggae", "folk/country", "pop", "jazz/pop", "indierock"),
        "penalize_genres": ("metal", "hard rock", "punk", "grunge", "hardcore", "alt. rock", "hip-hop", "rap", "industrial", "classical", "classique"),
    },
    "focus": {
        "label": "Focus",
        "caption": "steady instrumental groove 75-110 BPM, minimal or zero vocals, smooth warm production, gentle rhythmic pulse, deep concentration",
        "seed_artists": (
            "Miles Davis", "Bill Evans", "Dave Brubeck", "John Coltrane", "Thelonious Monk",
            "Brian Eno", "Aphex Twin", "Boards of Canada", "Tycho", "Khruangbin",
            "Isao Tomita", "Hans Zimmer", "Philip Glass", "Vangelis",
        ),
        "boost_genres": ("jazz", "jazz lounge", "ambient", "electronic", "classique", "classical", "soundtrack", "abstract", "instrumental", "lounge"),
        "penalize_genres": ("metal", "hard rock", "punk", "hip-hop", "rap", "pop", "country", "grunge", "alt. rock"),
    },
    "chill": {
        "label": "Chill",
        "caption": "warm relaxed mellow groove 70-95 BPM, soft brushed drums, lush electric piano, gentle acoustic guitar, calm effortless vibe",
        "seed_artists": (
            "Jack Johnson", "Norah Jones", "Massive Attack", "Zero 7", "Air", "Portishead",
            "Bill Evans", "Chet Baker", "Nick Drake", "Bon Iver", "Sade", "Khruangbin",
            "Mazzy Star", "Tracy Chapman", "Bob Marley", "Thievery Corporation",
        ),
        "boost_genres": ("lounge", "jazz lounge", "jazz", "reggae", "folk", "soul", "ambient", "abstract", "blues/folk"),
        "penalize_genres": ("metal", "hard rock", "punk", "grunge", "alt. rock", "hip-hop", "rap", "hardcore"),
    },
    "upbeat": {
        "label": "Upbeat",
        "caption": "bright joyful upbeat rhythm 115-128 BPM, tight funky bassline, crisp snare drums, brass hooks, feel-good sunny dance energy",
        "seed_artists": (
            "Stevie Wonder", "Prince", "Earth, Wind & Fire", "Parliament", "Funkadelic",
            "James Brown", "Talking Heads", "Daft Punk", "OutKast", "Sly & The Family Stone",
            "Michael Jackson", "Bee Gees", "Chic", "Curtis Mayfield", "Gorillaz",
        ),
        "boost_genres": ("funk/soul", "soul, funk", "disco", "dance", "pop", "r&b", "reggae", "electronic"),
        "penalize_genres": ("metal", "classical", "classique", "ambient", "folk/country", "country", "grunge"),
    },
    "acoustic": {
        "label": "Acoustic",
        "caption": "intimate warm acoustic guitar, natural wooden tone, organic light percussion, close expressive vocals, stripped back room recording",
        "seed_artists": (
            "Nick Drake", "Cat Stevens", "Simon & Garfunkel", "Bob Dylan", "Joni Mitchell",
            "Neil Young", "Tracy Chapman", "Jack Johnson", "Elliott Smith", "James Taylor",
            "Leonard Cohen", "Johnny Cash", "Willie Nelson", "John Prine",
        ),
        "boost_genres": ("folk", "folk/country", "acoustic", "country", "blues/folk", "singer"),
        "penalize_genres": ("electronic", "hip-hop", "rap", "metal", "hard rock", "punk", "dance", "techno"),
    },
    "late_night": {
        "label": "Late Night",
        "caption": "moody nocturnal atmospheric groove 75-100 BPM, deep bass, reverb-soaked guitar, smoky sax or trumpet, slow hypnotic pulse",
        "seed_artists": (
            "Miles Davis", "Chet Baker", "Massive Attack", "Portishead", "Tom Waits",
            "Leonard Cohen", "Sade", "Pink Floyd", "Radiohead", "Morphine",
            "Nina Simone", "Billie Holiday", "Mazzy Star", "Air", "Zero 7",
        ),
        "boost_genres": ("jazz", "jazz lounge", "lounge", "blues", "abstract", "soul", "r&b", "ambient", "electronic"),
        "penalize_genres": ("punk", "hard rock", "metal", "country", "pop", "comedy", "ska"),
    },
}

BRIDGE_RE = re.compile(r"^\s*(?:hey\s+dj[,\s]+)?(?:bridge|path|segue|from)\s+(.+?)\s+(?:to|into|->)\s+(.+?)\s*$", re.IGNORECASE)
PREFIX_RE = re.compile(
    r"^\s*(?:hey\s+(?:dj|needledrop)[,\s]*|ok\s+dj[,\s]*|a\s+dj[,\s]*|dj[,\s]+)?(?:please\s+)?"
    r"(?:play\s+me\s+|play\s+|put\s+on\s+|give\s+me\s+|how\s+about\s+|i\s+want\s+|switch\s+to\s+|queue\s+|try\s+|spin\s+)*"
    r"(?:some\s+|something\s+like\s+|something\s+in\s+the\s+vein\s+of\s+|something\s+|music\s+like\s+|tracks?\s+like\s+|vibe\s+like\s+|like\s+|a\s+little\s+)*",
    re.IGNORECASE,
)

GENERIC_VIBE_WORDS = {
    "jazz", "rock", "blues", "folk", "funk", "soul", "pop", "metal", "country",
    "classical", "ambient", "chill", "lofi", "lo-fi", "electronic", "techno",
    "house", "disco", "indie", "punk", "reggae", "hip", "hop", "rap", "synth",
    "acoustic", "instrumental", "music", "songs", "tracks", "hits", "radio",
    "vibe", "vibes", "mix", "playlist", "stuff",
}

PRE_HINT_SKIP_WORDS = {"jazz", "blues", "ambient", "vibe", "radio", "hits", "music", "playlist", "mix"}


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _strip_parens(s: str) -> str:
    return re.sub(r"\s*[\(\[].*?[\)\]]\s*", " ", s or "").strip()


def _strip_the(s: str) -> str:
    low = (s or "").strip().lower()
    return low[4:].strip() if low.startswith("the ") else low


def _title_grounded_in_speech(title: str, utterances: list[str]) -> bool:
    tn = _norm_text(_strip_parens(title))
    if len(tn) < 3:
        return False
    t_words = [w for w in tn.split() if len(w) >= 3 and w not in {"the", "and", "for", "with"}]
    for utt in utterances:
        un = _norm_text(utt)
        if not un:
            continue
        if tn in un or un in tn:
            return True
        if len(tn) >= 6 and difflib.SequenceMatcher(None, tn, un).ratio() >= 0.62:
            return True
        if t_words:
            u_words = set(un.split())
            if sum(1 for w in t_words if w in u_words) / len(t_words) >= 0.5:
                return True
    return False


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def _extract_feature_tensor(out: Any):
    import torch

    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    return out[0]


def _quality_score(row: dict[str, Any]) -> tuple[int, int, int]:
    ext_r = EXT_RANK.get((row.get("ext") or "").lower(), 0)
    br = int(row.get("bitrate") or 0)
    sr = int(row.get("sample_rate") or 0)
    return (ext_r, br, sr)


LIVE_RE = re.compile(r"\b(live|in concert|concert|unplugged|bbc session|at the)\b", re.IGNORECASE)
ACOUSTIC_RE = re.compile(r"\bacoustic\b", re.IGNORECASE)
ALT_RE = re.compile(r"\b(demo|remix|instrumental|karaoke|rehearsal|outtake|alternate|commentary)\b", re.IGNORECASE)


def _version_kind(title: str, album: str = "", rel_path: str = "") -> str:
    if LIVE_RE.search(title or "") or LIVE_RE.search(album or ""):
        return "live"
    if ACOUSTIC_RE.search(title or ""):
        return "acoustic"
    if ALT_RE.search(title or ""):
        return "alt"
    return "studio"


def _version_penalty(kind: str, pref: str) -> int:
    if pref == "live":
        return {"live": 0, "studio": 2, "acoustic": 2, "alt": 3}.get(kind, 2)
    if pref == "acoustic":
        return {"acoustic": 0, "studio": 1, "live": 2, "alt": 3}.get(kind, 2)
    if pref == "any":
        return 0
    # Default: studio first!
    return {"studio": 0, "alt": 2, "acoustic": 2, "live": 3}.get(kind, 1)


def _canon_key(artist: str | None, title: str | None, fallback_id: int) -> tuple[str, str]:
    a = (artist or "").strip().lower()
    t = (title or "").strip().lower()
    if a and t:
        return (a, t)
    return ("__id__", str(fallback_id))


def _maybe_expand_with_openrouter(text: str) -> str | None:
    """Optional cloud LLM translation (only active when OPENROUTER_API_KEY is set)."""
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.environ.get("NEEDLEDROP_OPENROUTER_MODEL") or os.environ.get("AMBIANCE_OPENROUTER_MODEL", "google/gemini-2.0-flash-001")
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Translate the user's music request into a concise 10-18 word sonic descriptor "
                        "for CLAP audio retrieval (instruments, era, tempo, mood, texture). Output only the phrase."
                    ),
                },
                {"role": "user", "content": text},
            ],
            "max_tokens": 60,
            "temperature": 0.4,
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
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            out = data["choices"][0]["message"]["content"].strip()
            return out if out else None
    except Exception:  # noqa: BLE001
        return None


MAX_SESSIONS = 64


def _norm_client_id(client_id: str | None) -> str:
    raw = re.sub(r"[^A-Za-z0-9_.:-]", "_", str(client_id or "").strip())[:64]
    return raw or "desktop"


class ClientSession:
    """Lightweight per-device DJ state (shares the read-only CLAP matrix across clients)."""

    def __init__(self) -> None:
        self.session_vec: np.ndarray | None = None
        self.session_label: str | None = None
        self.session_context: str = "freeform"
        self.active_mood: str | None = None
        self.locked_artist: str | None = None
        self.vibe_mode: str = "drift"  # "drift" | "lock" | "explore"
        self.vibe_memory: dict[str, np.ndarray] = {}
        self.recent_ids: deque[int] = deque(maxlen=120)
        self.recent_artists: deque[str] = deque(maxlen=4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_vec": [round(float(x), 5) for x in self.session_vec.tolist()] if self.session_vec is not None else None,
            "session_label": self.session_label,
            "session_context": self.session_context,
            "locked_artist": self.locked_artist,
            "vibe_mode": self.vibe_mode,
            "active_mood": self.active_mood,
            "recent_ids": list(self.recent_ids),
            "recent_artists": list(self.recent_artists),
            "vibe_memory": {
                k: [round(float(x), 5) for x in v.tolist()]
                for k, v in self.vibe_memory.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClientSession":
        sess = cls()
        if not isinstance(data, dict):
            return sess
        sv = data.get("session_vec")
        if isinstance(sv, list) and len(sv) == 512:
            sess.session_vec = _norm(np.asarray(sv, dtype=np.float32))
        if isinstance(data.get("session_label"), str) or data.get("session_label") is None:
            sess.session_label = data.get("session_label")
        if isinstance(data.get("session_context"), str) and data.get("session_context"):
            sess.session_context = data["session_context"]
        la = data.get("locked_artist")
        sess.locked_artist = la if isinstance(la, str) and la.strip() else None
        vm = str(data.get("vibe_mode") or "drift").lower()
        if vm in {"drift", "lock", "explore"}:
            sess.vibe_mode = vm
        am = data.get("active_mood")
        sess.active_mood = am if isinstance(am, str) and am.strip() else None
        rids = data.get("recent_ids")
        if isinstance(rids, list):
            sess.recent_ids = deque((int(x) for x in rids[-120:] if x is not None), maxlen=120)
        rarts = data.get("recent_artists")
        if isinstance(rarts, list):
            sess.recent_artists = deque((str(x) for x in rarts[-4:] if x), maxlen=4)
        mem_raw = data.get("vibe_memory")
        if isinstance(mem_raw, dict):
            restored: dict[str, np.ndarray] = {}
            for k, v in list(mem_raw.items())[-32:]:
                if isinstance(k, str) and isinstance(v, list) and len(v) == 512:
                    restored[k] = _norm(np.asarray(v, dtype=np.float32))
            sess.vibe_memory = restored
        return sess


class SonicEngine:
    """Manages in-memory CLAP embeddings, CPU text encoding, deduplication, and skip-driven vibe steering."""

    def __init__(
        self,
        db_path: str = "data/library.db",
        hf_cache: str = "data/hf_cache",
        model_id: str = DEFAULT_CLAP_MODEL,
        progress_path: str = "data/embed_progress.json",
        state_path: str = "data/session_state.json",
        ml_worker: Any = None,
    ) -> None:
        self.db_path = db_path
        self.hf_cache = hf_cache
        self.model_id = model_id
        self.progress_path = Path(progress_path)
        self.state_path = Path(state_path)
        self.ml_worker = ml_worker

        self._lock = threading.RLock()
        self._clap_processor: Any = None
        self._clap_model: Any = None

        self.meta: list[dict[str, Any]] = []
        self.mat: np.ndarray = np.zeros((0, 512), dtype=np.float32)
        self.id_to_idx: dict[int, int] = {}
        self.canonical_mask: np.ndarray = np.zeros((0,), dtype=bool)
        self.known_artists: list[str] = []
        self.title_index: list[tuple[int, str, str, set[str]]] = []
        self.artist_counts: dict[str, int] = {}
        self.loaded_count: int = 0
        self.total_tracks: int = 0

        self.session_id: str = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        self._sessions: dict[str, ClientSession] = {"desktop": ClientSession()}
        self.banned_ids: set[int] = set()
        self.rng = np.random.default_rng()

        self._load_banned()
        self.reload_if_grown(force=True)
        self._load_state()

    def _get_session_locked(self, client_id: str | None = None) -> ClientSession:
        cid = _norm_client_id(client_id)
        sess = self._sessions.get(cid)
        if sess is not None:
            # Refresh MRU position
            self._sessions.pop(cid, None)
            self._sessions[cid] = sess
            return sess
        sess = ClientSession()
        self._sessions[cid] = sess
        while len(self._sessions) > MAX_SESSIONS:
            victim = next((k for k in self._sessions if k != "desktop"), None)
            if victim is None:
                break
            self._sessions.pop(victim, None)
        return sess

    @property
    def session_vec(self) -> np.ndarray | None:
        return self._get_session_locked("desktop").session_vec

    @session_vec.setter
    def session_vec(self, val: np.ndarray | None) -> None:
        self._get_session_locked("desktop").session_vec = val

    @property
    def session_label(self) -> str | None:
        return self._get_session_locked("desktop").session_label

    @session_label.setter
    def session_label(self, val: str | None) -> None:
        self._get_session_locked("desktop").session_label = val

    @property
    def session_context(self) -> str:
        return self._get_session_locked("desktop").session_context

    @session_context.setter
    def session_context(self, val: str) -> None:
        self._get_session_locked("desktop").session_context = val

    @property
    def active_mood(self) -> str | None:
        return self._get_session_locked("desktop").active_mood

    @active_mood.setter
    def active_mood(self, val: str | None) -> None:
        self._get_session_locked("desktop").active_mood = val

    @property
    def locked_artist(self) -> str | None:
        return self._get_session_locked("desktop").locked_artist

    @locked_artist.setter
    def locked_artist(self, val: str | None) -> None:
        self._get_session_locked("desktop").locked_artist = val

    @property
    def vibe_mode(self) -> str:
        return self._get_session_locked("desktop").vibe_mode

    @vibe_mode.setter
    def vibe_mode(self, val: str) -> None:
        self._get_session_locked("desktop").vibe_mode = val

    @property
    def vibe_memory(self) -> dict[str, np.ndarray]:
        return self._get_session_locked("desktop").vibe_memory

    @vibe_memory.setter
    def vibe_memory(self, val: dict[str, np.ndarray]) -> None:
        self._get_session_locked("desktop").vibe_memory = val

    @property
    def recent_ids(self) -> deque[int]:
        return self._get_session_locked("desktop").recent_ids

    @recent_ids.setter
    def recent_ids(self, val: deque[int]) -> None:
        self._get_session_locked("desktop").recent_ids = val

    @property
    def recent_artists(self) -> deque[str]:
        return self._get_session_locked("desktop").recent_artists

    @recent_artists.setter
    def recent_artists(self, val: deque[str]) -> None:
        self._get_session_locked("desktop").recent_artists = val

    def _remember_context_vec_locked(
        self, ctx_key: str, vec: np.ndarray | None, sess: ClientSession | None = None
    ) -> None:
        if not ctx_key or vec is None:
            return
        s = sess if sess is not None else self._get_session_locked("desktop")
        nv = _norm(vec.astype(np.float32))
        if ctx_key in s.vibe_memory:
            s.vibe_memory.pop(ctx_key, None)
        s.vibe_memory[ctx_key] = nv
        while len(s.vibe_memory) > 32:
            oldest_key = next(iter(s.vibe_memory))
            s.vibe_memory.pop(oldest_key, None)

    def _blend_with_memory_locked(
        self, ctx_key: str, base_vec: np.ndarray, sess: ClientSession | None = None
    ) -> tuple[np.ndarray, bool]:
        s = sess if sess is not None else self._get_session_locked("desktop")
        mem = s.vibe_memory.get(ctx_key)
        if mem is None or mem.shape != base_vec.shape:
            return _norm(base_vec), False
        return _norm(0.70 * mem + 0.30 * base_vec), True

    def _load_state(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            with self._lock:
                if isinstance(data.get("sessions"), dict):
                    loaded: dict[str, ClientSession] = {}
                    for raw_cid, sdata in list(data["sessions"].items())[-MAX_SESSIONS:]:
                        if isinstance(raw_cid, str) and isinstance(sdata, dict):
                            loaded[_norm_client_id(raw_cid)] = ClientSession.from_dict(sdata)
                    if "desktop" not in loaded:
                        loaded["desktop"] = ClientSession()
                    self._sessions = loaded
                else:
                    # Migrate legacy v1 flat session_state.json into "desktop"
                    self._sessions = {"desktop": ClientSession.from_dict(data)}
        except Exception:  # noqa: BLE001
            pass

    def _save_state(self) -> None:
        try:
            with self._lock:
                payload = {
                    "version": 2,
                    "sessions": {cid: s.to_dict() for cid, s in self._sessions.items()},
                }
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except Exception:  # noqa: BLE001
            pass

    def get_session_info(self, client_id: str = "desktop") -> dict[str, Any]:
        with self._lock:
            sess = self._get_session_locked(client_id)
            return {
                "client_id": _norm_client_id(client_id),
                "locked_artist": sess.locked_artist,
                "active_mood": sess.active_mood,
                "vibe_mode": sess.vibe_mode,
                "session_label": sess.session_label,
                "session_active": sess.session_vec is not None,
            }

    def _load_banned(self) -> None:
        conn = connect_db(self.db_path)
        try:
            rows = conn.execute("SELECT DISTINCT track_id FROM feedback WHERE event = 'ban'").fetchall()
            self.banned_ids = {int(r["track_id"]) for r in rows if r["track_id"] is not None}
        finally:
            conn.close()

    def reload_if_grown(self, force: bool = False) -> bool:
        """Hot-reload embeddings matrix if Pass 2 added >50 new tracks."""
        conn = connect_db(self.db_path)
        try:
            self.total_tracks = int(conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0])
            ok_count = int(conn.execute("SELECT COUNT(*) FROM track_embeddings WHERE status = 'ok'").fetchone()[0])
            if not force and (ok_count - self.loaded_count) < 50:
                return False

            rows = conn.execute(
                """
                SELECT t.id, t.path, t.rel_path, t.artist, t.album, t.title, t.year,
                       t.genre, t.ext, t.bitrate, t.sample_rate, t.duration_sec, e.embedding
                FROM track_embeddings e
                JOIN tracks t ON t.id = e.track_id
                WHERE e.status = 'ok' AND e.embedding IS NOT NULL
                ORDER BY t.id
                """
            ).fetchall()
        finally:
            conn.close()

        if not rows:
            with self._lock:
                self.meta = []
                self.mat = np.zeros((0, 512), dtype=np.float32)
                self.id_to_idx = {}
                self.canonical_mask = np.zeros((0,), dtype=bool)
                self.title_index = []
                self.artist_counts = {}
                self.loaded_count = 0
            return True

        meta: list[dict[str, Any]] = []
        vecs: list[np.ndarray] = []
        id_to_idx: dict[int, int] = {}
        best_by_key: dict[tuple[str, str], tuple[int, tuple[int, int, int]]] = {}

        for idx, r in enumerate(rows):
            v = np.frombuffer(r["embedding"], dtype=np.float16).astype(np.float32)
            v = _norm(v)
            vecs.append(v)
            item = {
                "id": int(r["id"]),
                "artist": r["artist"] or "(Unknown Artist)",
                "title": r["title"] or Path(r["rel_path"]).stem,
                "album": r["album"] or "",
                "year": int(r["year"]) if r["year"] else None,
                "genre": r["genre"] or "",
                "ext": (r["ext"] or "").lower(),
                "bitrate": int(r["bitrate"]) if r["bitrate"] else 0,
                "sample_rate": int(r["sample_rate"]) if r["sample_rate"] else 0,
                "duration_sec": float(r["duration_sec"]) if r["duration_sec"] else 0.0,
                "rel_path": r["rel_path"],
            }
            meta.append(item)
            id_to_idx[item["id"]] = idx

            key = _canon_key(r["artist"], r["title"], item["id"])
            q = _quality_score(item)
            prev = best_by_key.get(key)
            if prev is None or q > prev[1]:
                best_by_key[key] = (idx, q)

        mask = np.zeros((len(meta),), dtype=bool)
        for idx, _ in best_by_key.values():
            mask[idx] = True

        mat = np.vstack(vecs).astype(np.float32, copy=False)
        artist_set: dict[str, str] = {}
        artist_counts: dict[str, int] = {}
        title_index: list[tuple[int, str, str, set[str]]] = []
        for idx, item in enumerate(meta):
            a = item["artist"]
            if a and a != "(Unknown Artist)":
                artist_set.setdefault(a.lower(), a)
            if mask[idx]:
                if a and a != "(Unknown Artist)":
                    alow = a.lower()
                    artist_counts[alow] = artist_counts.get(alow, 0) + 1
                full_norm = _norm_text(item["title"])
                core_norm = _norm_text(_strip_parens(item["title"]))
                if full_norm or core_norm:
                    cn = core_norm or full_norm
                    title_index.append((idx, full_norm, cn, set(cn.split())))
        known_artists = sorted(artist_set.values(), key=lambda s: -len(s))

        with self._lock:
            self.meta = meta
            self.mat = mat
            self.id_to_idx = id_to_idx
            self.canonical_mask = mask
            self.known_artists = known_artists
            self.title_index = title_index
            self.artist_counts = artist_counts
            self.loaded_count = len(meta)
        return True

    def _ensure_clap_cpu(self) -> tuple[Any, Any]:
        """Lazy-load CLAP strictly on CPU (0 MB VRAM) so we never interfere with GPU tasks."""
        if self._clap_model is None or self._clap_processor is None:
            from transformers import ClapModel, ClapProcessor

            processor = ClapProcessor.from_pretrained(
                self.model_id, cache_dir=self.hf_cache, local_files_only=True
            )
            model = ClapModel.from_pretrained(
                self.model_id, cache_dir=self.hf_cache, local_files_only=True
            )
            model.eval()
            model.to("cpu")
            self._clap_processor = processor
            self._clap_model = model
        return self._clap_processor, self._clap_model

    def encode_text(self, text: str) -> np.ndarray:
        if self.ml_worker is not None:
            return self.ml_worker.encode_clap_text(
                text,
                model_id=self.model_id,
                cache_dir=self.hf_cache,
            )
        import torch

        processor, model = self._ensure_clap_cpu()
        inputs = processor(text=[text], padding=True, return_tensors="pt")
        with torch.no_grad():
            feats = _extract_feature_tensor(model.get_text_features(**inputs))
        return _norm(feats[0].float().cpu().numpy())

    def get_status(self, client_id: str = "desktop") -> dict[str, Any]:
        self.reload_if_grown()
        progress: dict[str, Any] = {}
        if self.progress_path.exists():
            try:
                progress = json.loads(self.progress_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                progress = {}
        with self._lock:
            sess = self._get_session_locked(client_id)
            return {
                "total_tracks": self.total_tracks,
                "embedded_loaded": self.loaded_count,
                "unique_canonical": int(self.canonical_mask.sum()),
                "banned_count": len(self.banned_ids),
                "vibe_mode": sess.vibe_mode,
                "locked_artist": sess.locked_artist,
                "session_active": sess.session_vec is not None,
                "session_label": sess.session_label,
                "active_mood": sess.active_mood,
                "embed_progress": progress,
            }

    def set_mode(self, mode: str, client_id: str = "desktop") -> str:
        m = (mode or "").strip().lower()
        if m not in {"drift", "lock", "explore"}:
            raise ValueError("mode must be one of: drift, lock, explore")
        with self._lock:
            sess = self._get_session_locked(client_id)
            sess.vibe_mode = m
            out = sess.vibe_mode
        self._save_state()
        return out

    def _format_track(self, idx: int, score: float | None = None, reason: str = "") -> dict[str, Any]:
        item = dict(self.meta[idx])
        item["score"] = round(float(score), 3) if score is not None else None
        item["reason"] = reason
        return item

    def _find_matching_indices(self, needle: str, field_priority: bool = True) -> list[int]:
        q = needle.strip().lower()
        if not q:
            return []
        tokens = [t for t in re.split(r"[^a-z0-9]+", q) if len(t) >= 2]
        scored: list[tuple[int, int]] = []
        for idx, item in enumerate(self.meta):
            if not self.canonical_mask[idx] or item["id"] in self.banned_ids:
                continue
            artist = item["artist"].lower()
            title = item["title"].lower()
            album = item["album"].lower()
            if q == artist:
                scored.append((100, idx))
            elif q in artist:
                scored.append((80, idx))
            elif q in title:
                scored.append((70, idx))
            elif q in album:
                scored.append((60, idx))
            elif tokens and len(tokens) > 1:
                hay = f"{artist} {title} {album}"
                if all(tok in hay for tok in tokens):
                    scored.append((45, idx))
        if not scored:
            return []
        scored.sort(key=lambda pair: (-pair[0], -_quality_score(self.meta[pair[1]])[0]))
        return [idx for _, idx in scored]

    def _strip_prefix(self, text: str) -> str:
        cleaned = PREFIX_RE.sub("", text).strip(" .,!?\"'")
        # Strip trailing mood fluff for artist checks if needed
        return cleaned

    def _bridge_command(
        self, a_text: str, b_text: str, steps: int = 8, client_id: str = "desktop"
    ) -> dict[str, Any]:
        a_matches = self._find_matching_indices(self._strip_prefix(a_text))
        b_matches = self._find_matching_indices(self._strip_prefix(b_text))
        if not a_matches or not b_matches:
            # Fall back to CLAP text encoding for missing end
            va = self.mat[a_matches[0]] if a_matches else self.encode_text(a_text)
            vb = self.mat[b_matches[0]] if b_matches else self.encode_text(b_text)
            start_idx = a_matches[0] if a_matches else None
            end_idx = b_matches[0] if b_matches else None
        else:
            start_idx = a_matches[0]
            end_idx = next((idx for idx in b_matches if idx != start_idx), b_matches[0])
            va, vb = self.mat[start_idx], self.mat[end_idx]

        used: set[int] = set()
        results: list[dict[str, Any]] = []
        if start_idx is not None:
            used.add(start_idx)
            results.append(self._format_track(start_idx, 1.0, "Bridge Start"))

        for s in range(1, steps + 1):
            alpha = s / (steps + 1)
            q = _norm((1.0 - alpha) * va + alpha * vb)
            scores = self.mat @ q
            order = np.argsort(-scores)
            for idx_raw in order:
                idx = int(idx_raw)
                if not self.canonical_mask[idx] or idx in used or self.meta[idx]["id"] in self.banned_ids:
                    continue
                used.add(idx)
                results.append(self._format_track(idx, float(scores[idx]), f"Bridge {int(alpha*100)}%"))
                break

        if end_idx is not None and end_idx not in used:
            results.append(self._format_track(end_idx, 1.0, "Bridge End"))

        with self._lock:
            sess = self._get_session_locked(client_id)
            sess.session_vec = _norm(0.5 * va + 0.5 * vb)
            sess.session_label = f"Bridge: {a_text.strip()} → {b_text.strip()}"
            label = sess.session_label
        self._save_state()

        return {
            "summary": f"Built {len(results)}-track sonic bridge from '{a_text.strip()}' to '{b_text.strip()}'.",
            "tracks": results,
            "session_active": True,
            "session_label": label,
        }

    def _in_era(self, year: int | None, year_min: int | None, year_max: int | None, pad: int = 2) -> bool:
        if year_min is None and year_max is None:
            return True
        if year is None:
            return False
        lo = (year_min - pad) if year_min is not None else 0
        hi = (year_max + pad) if year_max is not None else 9999
        return lo <= year <= hi

    def _find_artist_indices(self, artist_names: list[str]) -> list[int]:
        targets = [a.strip().lower() for a in artist_names if a.strip()]
        if not targets:
            return []
        target_cores = [_strip_the(t) for t in targets]
        exact: list[int] = []
        partial: list[int] = []
        for idx, item in enumerate(self.meta):
            if not self.canonical_mask[idx] or item["id"] in self.banned_ids:
                continue
            alow = item["artist"].lower()
            a_core = _strip_the(alow)
            if any(alow == t or a_core == tc for t, tc in zip(targets, target_cores)):
                exact.append(idx)
            elif any(
                (len(tc) >= 4 and tc in a_core) or (len(a_core) >= 5 and a_core in tc)
                for tc in target_cores
            ):
                partial.append(idx)
        return exact if exact else partial

    def _artist_matches_preferred(self, artist: str, preferred_artists: list[str] | None) -> bool:
        if not preferred_artists:
            return False
        alow = (artist or "").strip().lower()
        a_core = _strip_the(alow)
        for p in preferred_artists:
            plow = (p or "").strip().lower()
            if not plow:
                continue
            p_core = _strip_the(plow)
            if alow == plow or a_core == p_core:
                return True
            if (len(p_core) >= 4 and p_core in a_core) or (len(a_core) >= 5 and a_core in p_core):
                return True
        return False

    def _find_title_matches(
        self,
        queries: list[str],
        version_preference: str = "studio",
        preferred_artists: list[str] | None = None,
        allow_fuzzy: bool = True,
        from_preferred_tracks: bool = False,
    ) -> list[tuple[float, int]]:
        """Find exact and fuzzy canonical song-title matches ranked by artist, version, prominence, and quality."""
        if not queries:
            return []
        with self._lock:
            title_index = list(self.title_index)
            meta = self.meta
            banned = self.banned_ids
            artist_counts = self.artist_counts

        variants: list[str] = []
        seen_q: set[str] = set()
        for raw_q in queries:
            qn = _norm_text(raw_q)
            if len(qn) < 3:
                continue
            words = qn.split()
            if words and all(w in GENERIC_VIBE_WORDS for w in words):
                continue
            if qn not in seen_q:
                seen_q.add(qn)
                variants.append(qn)
            if " by " in qn:
                head = qn.split(" by ", 1)[0].strip()
                if len(head) >= 3 and head not in seen_q:
                    h_words = head.split()
                    if h_words and not all(w in GENERIC_VIBE_WORDS for w in h_words):
                        seen_q.add(head)
                        variants.append(head)

        if not variants:
            return []

        best_by_idx: dict[int, float] = {}
        for qn in variants:
            q_words = set(qn.split())
            q_word_list = qn.split()
            fuzzy_ok = (
                allow_fuzzy
                and len(qn) >= 8
                and len(q_words) >= 2
                and (from_preferred_tracks or q_word_list[-1] not in GENERIC_VIBE_WORDS)
            )
            q_len = len(qn)
            max_len_diff = max(6, int(q_len * 0.35))
            for idx, full_norm, core_norm, t_words in title_index:
                if meta[idx]["id"] in banned:
                    continue
                score = 0.0
                if qn == full_norm:
                    score = 1.01
                elif qn == core_norm:
                    score = 1.0
                elif fuzzy_ok and t_words and abs(len(core_norm) - q_len) <= max_len_diff:
                    overlap = len(q_words & t_words) / max(len(q_words), len(t_words))
                    if overlap >= 0.45:
                        ratio = difflib.SequenceMatcher(None, qn, core_norm).ratio()
                        if ratio >= 0.78:
                            score = ratio
                if score > 0.0:
                    prev = best_by_idx.get(idx, 0.0)
                    if score > prev:
                        best_by_idx[idx] = score

        if not best_by_idx:
            return []

        def _sort_key(pair: tuple[int, float]) -> tuple[Any, ...]:
            idx, score = pair
            item = meta[idx]
            is_exact = 0 if score >= 1.0 else 1
            artist_boost = 0 if self._artist_matches_preferred(item["artist"], preferred_artists) else 1
            vkind = _version_kind(item["title"], item["album"], item["rel_path"])
            vpen = _version_penalty(vkind, version_preference)
            prominence = -min(artist_counts.get(item["artist"].lower(), 0), 50)
            ext_r, br, sr = _quality_score(item)
            return (is_exact, artist_boost, vpen, -round(score, 2), prominence, -ext_r, -br, -sr)

        ranked = sorted(best_by_idx.items(), key=_sort_key)
        return [(score, idx) for idx, score in ranked]

    def _find_preferred_tracks(
        self,
        artist_indices: list[int],
        preferred_tracks: list[str],
        preferred_albums: list[str],
        year_min: int | None,
        year_max: int | None,
        version_preference: str = "studio",
    ) -> list[int]:
        """Rank tracks by requested hit titles, version preference (studio first!), exact title, then album/era."""
        if not artist_indices:
            return []
        t_norms = [re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() for t in preferred_tracks if t.strip()]
        a_norms = [re.sub(r"[^a-z0-9]+", " ", a.lower()).strip() for a in preferred_albums if a.strip()]

        tier1: list[tuple[int, int, int, int]] = []  # (hit_rank, version_pen, exact_pen, idx)
        tier2_pref: list[int] = []
        tier2_other: list[int] = []
        tier3_pref: list[int] = []
        tier3_other: list[int] = []

        for idx in artist_indices:
            item = self.meta[idx]
            title_norm = re.sub(r"[^a-z0-9]+", " ", item["title"].lower()).strip()
            album_norm = re.sub(r"[^a-z0-9]+", " ", item["album"].lower()).strip()
            vkind = _version_kind(item["title"], item["album"], item["rel_path"])
            vpen = _version_penalty(vkind, version_preference)

            hit_rank = None
            exact_pen = 1
            for pos, tn in enumerate(t_norms):
                if not tn:
                    continue
                if title_norm == tn:
                    hit_rank = pos
                    exact_pen = 0
                    break
                if tn in title_norm or (len(title_norm) >= 4 and title_norm in tn):
                    hit_rank = pos
                    exact_pen = 1
                    break

            if hit_rank is not None:
                tier1.append((hit_rank, vpen, exact_pen, idx))
            elif (a_norms and any(an in album_norm for an in a_norms if an)) or (
                (year_min is not None or year_max is not None) and self._in_era(item["year"], year_min, year_max, pad=2)
            ):
                if vpen == 0:
                    tier2_pref.append(idx)
                else:
                    tier2_other.append(idx)
            else:
                if vpen == 0:
                    tier3_pref.append(idx)
                else:
                    tier3_other.append(idx)

        # Put preferred version (e.g. studio) & exact title match ahead of live/acoustic variants
        tier1.sort(key=lambda tup: (tup[1], tup[2], tup[0]))
        out = [tup[3] for tup in tier1]
        for bucket in (tier2_pref, tier2_other, tier3_pref, tier3_other):
            if bucket:
                self.rng.shuffle(bucket)
                out.extend(bucket)
        return out

    def browse_artists(self, query: str = "", limit: int = 80) -> list[dict[str, Any]]:
        self.reload_if_grown()
        q = (query or "").strip().lower()
        with self._lock:
            display_names: dict[str, str] = {}
            for a in self.known_artists:
                display_names.setdefault(a.lower(), a)
            counts = dict(self.artist_counts)
        items: list[tuple[int, int, str]] = []
        for alow, cnt in counts.items():
            name = display_names.get(alow, alow)
            if not name or name == "(Unknown Artist)":
                continue
            nlow = name.lower()
            if q:
                if nlow.startswith(q):
                    rank = 0
                elif q in nlow:
                    rank = 1
                else:
                    continue
            else:
                rank = 0
            items.append((rank, -cnt, name))
        items.sort(key=lambda t: (t[0], t[1], t[2].lower()))
        return [{"name": name, "count": -ncnt} for _, ncnt, name in items[: max(1, min(300, int(limit)))]]

    def browse_genres(self, limit: int = 50) -> list[dict[str, Any]]:
        self.reload_if_grown()
        with self._lock:
            counts: dict[str, int] = {}
            casings: dict[str, dict[str, int]] = {}
            for idx, item in enumerate(self.meta):
                if not self.canonical_mask[idx] or item["id"] in self.banned_ids:
                    continue
                g = (item.get("genre") or "").strip()
                if not g:
                    continue
                glow = g.lower()
                counts[glow] = counts.get(glow, 0) + 1
                cmap = casings.setdefault(glow, {})
                cmap[g] = cmap.get(g, 0) + 1
        ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        out: list[dict[str, Any]] = []
        for glow, cnt in ranked[: max(1, min(200, int(limit)))]:
            best_name = max(casings[glow].items(), key=lambda p: p[1])[0]
            out.append({"name": best_name, "count": cnt})
        return out

    def play_filter(
        self,
        *,
        artist: str | None = None,
        genre: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        mood: str | None = None,
        lock_artist: bool = False,
        count: int = 20,
        client_id: str = "desktop",
    ) -> dict[str, Any]:
        self.reload_if_grown()
        lim = max(1, min(50, int(count or 20)))

        if artist and artist.strip():
            artist_clean = artist.strip()
            indices = self._find_artist_indices([artist_clean])
            if not indices:
                info = self.get_session_info(client_id)
                return {
                    "summary": f"No tracks found for '{artist_clean}'.",
                    "tracks": [],
                    "session_active": info["session_active"],
                    "session_label": info["session_label"],
                    "locked_artist": info["locked_artist"],
                    "vibe_mode": info["vibe_mode"],
                }
            ordered = self._find_preferred_tracks(indices, [], [], year_min, year_max, version_preference="studio")
            primary_artist = self.meta[ordered[0]]["artist"]
            seed_pool = ordered[: min(16, len(ordered))]
            centroid = _norm(self.mat[seed_pool].mean(axis=0))

            if lock_artist:
                with self._lock:
                    sess = self._get_session_locked(client_id)
                    sess.locked_artist = primary_artist
                    sess.vibe_mode = "lock"
                    sess.session_vec = centroid
                    sess.session_context = f"artist:{primary_artist.lower()}"
                    sess.active_mood = None
                    sess.session_label = f"🔒 {primary_artist}"
                    s_label = sess.session_label
                    s_locked = sess.locked_artist
                    s_mode = sess.vibe_mode
                self._save_state()
                tracks = [
                    self._format_track(idx, 1.0, f"Locked: {self.meta[idx]['artist']}")
                    for idx in ordered[:lim]
                ]
                return {
                    "summary": f"Locked strictly to {primary_artist} ({len(ordered)} tracks).",
                    "tracks": tracks,
                    "session_active": True,
                    "session_label": s_label,
                    "locked_artist": s_locked,
                    "vibe_mode": s_mode,
                }

            with self._lock:
                sess = self._get_session_locked(client_id)
                sess.locked_artist = None
                if sess.vibe_mode == "lock":
                    sess.vibe_mode = "drift"
                sess.session_vec = centroid
                sess.session_context = f"artist:{primary_artist.lower()}"
                sess.active_mood = None
                sess.session_label = primary_artist
                s_label = sess.session_label
                s_mode = sess.vibe_mode
            self._save_state()
            results: list[dict[str, Any]] = []
            seen_ids: set[int] = set()
            for idx in ordered[: min(6, lim)]:
                tid = self.meta[idx]["id"]
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                results.append(self._format_track(idx, 1.0, f"Artist: {self.meta[idx]['artist']}"))
            if len(results) < lim:
                results.extend(
                    self._rank_from_vector(
                        centroid,
                        count=lim - len(results),
                        exclude_ids=seen_ids,
                        reason="Related / Sonic",
                        year_min=year_min,
                        year_max=year_max,
                        version_preference="studio",
                        client_id=client_id,
                    )
                )
            return {
                "summary": f"Playing {primary_artist} + similar tracks.",
                "tracks": results,
                "session_active": True,
                "session_label": s_label,
                "locked_artist": None,
                "vibe_mode": s_mode,
            }

        if (genre and genre.strip()) or year_min is not None or year_max is not None:
            glow = (genre or "").strip().lower()
            studio_pool: list[int] = []
            other_pool: list[int] = []
            with self._lock:
                for idx, item in enumerate(self.meta):
                    if not self.canonical_mask[idx] or item["id"] in self.banned_ids:
                        continue
                    if glow and glow not in (item.get("genre") or "").lower():
                        continue
                    if (year_min is not None or year_max is not None) and not self._in_era(item.get("year"), year_min, year_max, pad=0):
                        continue
                    if _version_kind(item["title"], item["album"], item["rel_path"]) == "studio":
                        studio_pool.append(idx)
                    else:
                        other_pool.append(idx)
            if not studio_pool and not other_pool:
                info = self.get_session_info(client_id)
                return {
                    "summary": "No matching tracks found.",
                    "tracks": [],
                    "session_active": info["session_active"],
                    "session_label": info["session_label"],
                    "locked_artist": info["locked_artist"],
                    "vibe_mode": info["vibe_mode"],
                }
            self.rng.shuffle(studio_pool)
            self.rng.shuffle(other_pool)
            pool = studio_pool + other_pool
            seed_pool = pool[: min(16, len(pool))]
            centroid = _norm(self.mat[seed_pool].mean(axis=0))
            ctx_key = f"genre:{glow}" if glow else f"decade:{year_min}-{year_max}"
            parts: list[str] = []
            if genre and genre.strip():
                parts.append(genre.strip())
            if year_min is not None and year_max is not None:
                parts.append(f"{year_min}s" if (year_max - year_min) == 9 and year_min % 10 == 0 else f"{year_min}–{year_max}")
            elif year_min is not None:
                parts.append(f"{year_min}+")
            label = " • ".join(parts) or "Filtered"
            with self._lock:
                sess = self._get_session_locked(client_id)
                blended, used_mem = self._blend_with_memory_locked(ctx_key, centroid, sess=sess)
                sess.locked_artist = None
                if sess.vibe_mode == "lock":
                    sess.vibe_mode = "drift"
                sess.session_vec = blended
                sess.session_context = ctx_key
                sess.active_mood = None
                sess.session_label = label
                s_label = sess.session_label
                s_mode = sess.vibe_mode
                if used_mem and pool:
                    scores = (self.mat[pool] @ blended) + self.rng.normal(0.0, 0.025, size=(len(pool),)).astype(np.float32)
                    order = np.argsort(-scores)
                    ranked_pool = [pool[int(i)] for i in order]
                else:
                    ranked_pool = pool
            self._save_state()
            tracks = [self._format_track(idx, 1.0, label) for idx in ranked_pool[:lim]]
            mem_note = " (remembered vibe)" if used_mem else ""
            return {
                "summary": f"Playing {label} ({len(pool)} matching tracks){mem_note}.",
                "tracks": tracks,
                "session_active": True,
                "session_label": s_label,
                "locked_artist": None,
                "vibe_mode": s_mode,
            }

        if mood and mood.strip():
            mkey = mood.strip().lower().replace(" ", "_")
            profile = MOOD_PROFILES.get(mkey)
            seed_artists: tuple[str, ...] = ()
            if profile:
                nice = profile["label"]
                desc = profile["caption"]
                seed_artists = profile.get("seed_artists", ())
                boost_genres = profile.get("boost_genres", ())
                penalize_genres = profile.get("penalize_genres", ())
            else:
                nice = mkey.replace("_", " ").title()
                desc = mood.strip()
                boost_genres = ()
                penalize_genres = ()

            seed_idxs: list[int] = []
            if seed_artists:
                for sa in seed_artists:
                    matches = self._find_artist_indices([sa])
                    studio = [
                        i for i in matches
                        if _version_kind(self.meta[i]["title"], self.meta[i]["album"], self.meta[i]["rel_path"]) == "studio"
                    ]
                    pick_pool = studio if studio else matches
                    if pick_pool:
                        self.rng.shuffle(pick_pool)
                        seed_idxs.extend(pick_pool[:3])
                self.rng.shuffle(seed_idxs)
                seed_idxs = seed_idxs[:30]

            if len(seed_idxs) >= 3:
                qvec = _norm(self.mat[seed_idxs].mean(axis=0))
                rel_set = {a.lower() for a in seed_artists}
            else:
                qvec = self.encode_text(desc)
                rel_set = set()

            ctx_key = f"mood:{mkey}"
            with self._lock:
                sess = self._get_session_locked(client_id)
                blended, used_mem = self._blend_with_memory_locked(ctx_key, qvec, sess=sess)
                sess.locked_artist = None
                if sess.vibe_mode == "lock":
                    sess.vibe_mode = "drift"
                sess.session_vec = blended
                sess.session_context = ctx_key
                sess.active_mood = mkey
                sess.session_label = f"Mood: {nice}"
                s_label = sess.session_label
                s_mode = sess.vibe_mode
            self._save_state()
            tracks = self._rank_from_vector(
                blended,
                count=lim,
                exclude_ids=set(),
                reason=f"Mood: {nice}",
                related_artists=rel_set,
                version_preference="studio",
                boost_genres=boost_genres,
                penalize_genres=penalize_genres,
                client_id=client_id,
            )
            mem_note = " (remembered vibe)" if used_mem else ""
            return {
                "summary": f"Playing {nice} vibe from your library{mem_note}.",
                "tracks": tracks,
                "session_active": True,
                "session_label": s_label,
                "locked_artist": None,
                "vibe_mode": s_mode,
            }

        info = self.get_session_info(client_id)
        return {
            "summary": "Fresh picks from your library.",
            "tracks": self.next_tracks(lim, client_id=client_id),
            "session_active": info["session_active"],
            "session_label": info["session_label"],
            "locked_artist": info["locked_artist"],
            "vibe_mode": info["vibe_mode"],
        }

    def start_freeform(self, count: int = 20, client_id: str = "desktop") -> dict[str, Any]:
        """Clear all artist/mood/genre locks and start wandering freely from a fresh random track."""
        self.reload_if_grown()
        lim = max(1, min(50, int(count or 20)))
        with self._lock:
            sess = self._get_session_locked(client_id)
            sess.locked_artist = None
            sess.vibe_mode = "drift"
            if len(self.meta) == 0:
                return {
                    "summary": "Library is empty.",
                    "tracks": [],
                    "session_active": False,
                    "session_label": "Freeform Drift",
                    "locked_artist": None,
                    "vibe_mode": "drift",
                }
            valid = [
                int(i)
                for i in np.flatnonzero(self.canonical_mask)
                if self.meta[int(i)]["id"] not in self.banned_ids
            ]
            fresh = [i for i in valid if self.meta[i]["id"] not in sess.recent_ids]
            pool = fresh if fresh else (valid if valid else [int(i) for i in np.flatnonzero(self.canonical_mask)])
            seed_idx = int(self.rng.choice(pool))
            seed_id = self.meta[seed_idx]["id"]
            sess.session_vec = self.mat[seed_idx].copy()
            sess.session_context = "freeform"
            sess.active_mood = None
            sess.session_label = "Freeform Drift"
            vec = sess.session_vec.copy()
            first = self._format_track(seed_idx, 1.0, "Freeform")
        self._save_state()
        rest = self._rank_from_vector(
            vec, count=max(0, lim - 1), exclude_ids={seed_id}, reason="Freeform Drift", client_id=client_id
        )
        return {
            "summary": "Freeform drift across your whole library.",
            "tracks": [first, *rest],
            "session_active": True,
            "session_label": "Freeform Drift",
            "locked_artist": None,
            "vibe_mode": "drift",
        }

    def set_artist_lock(self, artist: str | None, client_id: str = "desktop") -> dict[str, Any]:
        if artist and artist.strip():
            return self.play_filter(artist=artist.strip(), lock_artist=True, count=20, client_id=client_id)
        with self._lock:
            sess = self._get_session_locked(client_id)
            sess.locked_artist = None
            if sess.vibe_mode == "lock":
                sess.vibe_mode = "drift"
            if sess.session_label and sess.session_label.startswith("🔒 "):
                sess.session_label = sess.session_label[2:].strip()
            res = {
                "summary": "Artist lock cleared — drifting freely again.",
                "locked_artist": None,
                "vibe_mode": sess.vibe_mode,
                "session_label": sess.session_label,
                "tracks": [],
            }
        self._save_state()
        return res

    def handle_command(
        self,
        text: str,
        now_playing: dict[str, Any] | None = None,
        alt_text: str | None = None,
        client_id: str = "desktop",
    ) -> dict[str, Any]:
        self.reload_if_grown()
        raw = (text or "").strip()
        if not raw:
            info = self.get_session_info(client_id)
            return {
                "summary": "Fresh picks from your library.",
                "tracks": self.next_tracks(15, client_id=client_id),
                "session_active": info["session_active"],
                "session_label": info["session_label"],
            }

        with self._lock:
            if len(self.meta) == 0:
                return {
                    "summary": "No CLAP embeddings loaded yet — still indexing.",
                    "tracks": [],
                    "session_active": False,
                    "session_label": None,
                }
            known_artists = list(self.known_artists)
        known_artist_cores = {_strip_the(a.lower()) for a in known_artists}

        # Pre-check for exact or fuzzy library song-title matches to guide the DJ brain
        raw_title_candidates: list[str] = []
        for cand_src in ([raw, alt_text] if alt_text else [raw]):
            stripped = self._strip_prefix(cand_src)
            if not stripped:
                continue
            sn = _norm_text(stripped)
            if not sn or _strip_the(sn) in known_artist_cores:
                continue
            if any(w in PRE_HINT_SKIP_WORDS for w in sn.split()):
                continue
            raw_title_candidates.append(stripped)

        pre_title_hits = (
            self._find_title_matches(raw_title_candidates, allow_fuzzy=True)
            if raw_title_candidates
            else []
        )
        title_hints: list[str] = []
        if pre_title_hits:
            grouped_titles: dict[str, tuple[str, list[str]]] = {}
            for _score, idx in pre_title_hits:
                item = self.meta[idx]
                t_key = _norm_text(_strip_parens(item["title"])) or _norm_text(item["title"])
                if t_key not in grouped_titles:
                    if len(grouped_titles) >= 4:
                        continue
                    grouped_titles[t_key] = (item["title"], [])
                disp_title, artists_for_title = grouped_titles[t_key]
                if item["artist"] not in artists_for_title and len(artists_for_title) < 4:
                    artists_for_title.append(item["artist"])
                grouped_titles[t_key] = (disp_title, artists_for_title)
            for disp_title, artists_for_title in grouped_titles.values():
                title_hints.append(f"\"{disp_title}\" ({', '.join(artists_for_title)})")

        plan = interpret_request(
            raw,
            known_artists,
            now_playing=now_playing,
            alt_text=alt_text,
            title_hints=title_hints or None,
        )
        intent = plan["intent"]

        if intent in {"skip", "pause", "resume", "star", "ignore", "generate", "stop_generate"}:
            if intent == "generate":
                if plan.get("after_current"):
                    default_summary = f"Riffing up next: {plan.get('gen_title') or 'AI Track'} (finishes while current track plays)..."
                else:
                    default_summary = f"Starting AI Radio: {plan.get('gen_title') or 'AI Track'}..."
            elif intent == "stop_generate":
                default_summary = "Stopped AI radio — switching back to your local library."
            else:
                default_summary = f"Heard '{raw}' → {intent}."
            info = self.get_session_info(client_id)
            return {
                "summary": plan["explanation"] or default_summary,
                "control_action": intent,
                "tracks": [],
                "plan": plan,
                "session_active": info["session_active"],
                "session_label": info["session_label"],
            }

        if intent == "lock_artist":
            target = (
                (plan["artists"][0] if plan.get("artists") else None)
                or (
                    str(now_playing.get("artist")).strip()
                    if now_playing and not now_playing.get("is_generated") and now_playing.get("artist")
                    else None
                )
            )
            if not target:
                info = self.get_session_info(client_id)
                return {
                    "summary": "Say an artist name or play a library track first to lock.",
                    "control_action": "ignore",
                    "tracks": [],
                    "plan": plan,
                    "session_active": info["session_active"],
                    "session_label": info["session_label"],
                    "locked_artist": info["locked_artist"],
                    "vibe_mode": info["vibe_mode"],
                }
            res = self.set_artist_lock(target, client_id=client_id)
            already_playing = bool(
                now_playing
                and not now_playing.get("is_generated")
                and res.get("locked_artist")
                and str(now_playing.get("artist") or "").strip().lower()
                == str(res["locked_artist"]).strip().lower()
            )
            return {
                **res,
                "control_action": "lock_artist",
                "keep_current": already_playing,
                "plan": plan,
            }

        if intent == "unlock_artist":
            res = self.set_artist_lock(None, client_id=client_id)
            return {
                **res,
                "control_action": "unlock_artist",
                "plan": plan,
            }

        if intent == "freeform":
            res = self.start_freeform(count=20, client_id=client_id)
            res["plan"] = plan
            return res

        if intent == "mood" and plan.get("mood"):
            res = self.play_filter(mood=str(plan["mood"]), count=20, client_id=client_id)
            res["plan"] = plan
            return res

        if intent == "bridge" and plan.get("bridge_from") and plan.get("bridge_to"):
            with self._lock:
                sess = self._get_session_locked(client_id)
                sess.locked_artist = None
                if sess.vibe_mode == "lock":
                    sess.vibe_mode = "drift"
            res = self._bridge_command(str(plan["bridge_from"]), str(plan["bridge_to"]), client_id=client_id)
            res["plan"] = plan
            return res

        # Intent == "play": Tier 1 (preferred hit tracks) -> Tier 2 (album/era) -> Tier 3 (related artists + CLAP)
        with self._lock:
            sess = self._get_session_locked(client_id)
            sess.locked_artist = None
            if sess.vibe_mode == "lock":
                sess.vibe_mode = "drift"
        artist_indices = self._find_artist_indices(plan["artists"])
        year_min = plan["year_min"]
        year_max = plan["year_max"]
        version_pref = plan.get("version_preference", "studio")
        related_low = {a.lower() for a in plan["related_artists"]}
        det_artists = plan.get("det_artists") or []

        speech_utterances = [self._strip_prefix(raw)] + ([self._strip_prefix(alt_text)] if alt_text else [])
        grounded_pref_tracks = [
            t for t in plan["preferred_tracks"] if _title_grounded_in_speech(t, speech_utterances)
        ]
        title_hits_from_plan = self._find_title_matches(
            grounded_pref_tracks,
            version_preference=version_pref,
            preferred_artists=plan["artists"],
            allow_fuzzy=True,
            from_preferred_tracks=True,
        )
        if not det_artists or not title_hits_from_plan:
            merged_by_idx: dict[int, float] = {idx: sc for sc, idx in title_hits_from_plan}
            for sc, idx in pre_title_hits:
                if sc > merged_by_idx.get(idx, 0.0):
                    merged_by_idx[idx] = sc
            if merged_by_idx:
                def _merge_key(pair: tuple[int, float]) -> tuple[Any, ...]:
                    idx, sc = pair
                    item = self.meta[idx]
                    is_exact = 0 if sc >= 1.0 else 1
                    artist_boost = 0 if self._artist_matches_preferred(item["artist"], plan["artists"]) else 1
                    vkind = _version_kind(item["title"], item["album"], item["rel_path"])
                    vpen = _version_penalty(vkind, version_pref)
                    prominence = -min(self.artist_counts.get(item["artist"].lower(), 0), 50)
                    ext_r, br, sr = _quality_score(item)
                    return (is_exact, artist_boost, vpen, -round(sc, 2), prominence, -ext_r, -br, -sr)

                title_hits = [(sc, idx) for idx, sc in sorted(merged_by_idx.items(), key=_merge_key)]
            else:
                title_hits = []
        else:
            title_hits = title_hits_from_plan

        # Hallucination guard: if the user did NOT name an artist and the LLM guessed an artist
        # that doesn't match any of the top library title hits, bypass the hallucinated artist.
        hallucinated_artist = False
        if artist_indices and not det_artists and title_hits:
            artist_idx_set = set(artist_indices)
            top_title_indices = [idx for _sc, idx in title_hits[:5]]
            if not any(idx in artist_idx_set for idx in top_title_indices):
                hallucinated_artist = True
                artist_indices = []

        if not artist_indices and title_hits:
            top_score, top_idx = title_hits[0]
            top_item = self.meta[top_idx]
            top_artist = top_item["artist"]
            top_title = top_item["title"]
            centroid = _norm(self.mat[top_idx])
            with self._lock:
                sess = self._get_session_locked(client_id)
                sess.session_vec = centroid
                sess.session_context = f"artist:{top_artist.lower()}"
                sess.active_mood = None
                sess.session_label = f"{top_artist} — {top_title}"
                s_label = sess.session_label
            self._save_state()

            results = []
            seen_ids: set[int] = set()
            seen_artist_titles: set[tuple[str, str]] = set()
            for _sc, idx in title_hits:
                if len(results) >= 3:
                    break
                item = self.meta[idx]
                tid = item["id"]
                if tid in seen_ids:
                    continue
                at_key = (item["artist"].lower(), _norm_text(_strip_parens(item["title"])))
                if at_key in seen_artist_titles and len(title_hits) > 1:
                    continue
                seen_ids.add(tid)
                seen_artist_titles.add(at_key)
                vkind = _version_kind(item["title"], item["album"], item["rel_path"])
                ver_tag = f" ({vkind})" if vkind != "studio" else ""
                results.append(self._format_track(idx, 1.0, f"Title Match: {item['artist']}{ver_tag}"))

            neighbors = self._rank_from_vector(
                centroid,
                count=14,
                exclude_ids=seen_ids,
                reason="Related / Sonic",
                related_artists=related_low,
                year_min=year_min,
                year_max=year_max,
                version_preference=version_pref,
                client_id=client_id,
            )
            results.extend(neighbors)

            summary = (
                f"Playing '{top_title}' by {top_artist}."
                if hallucinated_artist or not plan["explanation"]
                else plan["explanation"]
            )
            return {
                "summary": summary,
                "tracks": results,
                "plan": plan,
                "session_active": True,
                "session_label": s_label,
            }

        if artist_indices:
            ordered_artist = self._find_preferred_tracks(
                artist_indices,
                plan["preferred_tracks"],
                plan["preferred_albums"],
                year_min,
                year_max,
                version_preference=version_pref,
            )
            seed_pool = ordered_artist[: min(16, len(ordered_artist))]
            centroid = _norm(self.mat[seed_pool].mean(axis=0))
            artist_label = ", ".join(plan["artists"][:2])
            era_label = f" ({year_min}–{year_max})" if year_min and year_max else ""
            ver_label = f" [{version_pref}]" if version_pref in {"studio", "live", "acoustic"} else ""
            with self._lock:
                sess = self._get_session_locked(client_id)
                sess.session_vec = centroid
                sess.session_context = f"artist:{artist_label.lower()}"
                sess.active_mood = None
                sess.session_label = f"{artist_label}{era_label}{ver_label}"
                s_label = sess.session_label
            self._save_state()

            results: list[dict[str, Any]] = []
            seen_ids: set[int] = set()
            # Lead with up to 5 best-matching tracks from the requested artist(s)
            for idx in ordered_artist[:5]:
                tid = self.meta[idx]["id"]
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                vkind = _version_kind(self.meta[idx]["title"], self.meta[idx]["album"], self.meta[idx]["rel_path"])
                in_hits = idx in ordered_artist[: len(plan["preferred_tracks"])] if plan["preferred_tracks"] else False
                tag = "Radio Hit" if in_hits else "Match"
                ver_tag = f" ({vkind})" if vkind != "studio" else ""
                results.append(self._format_track(idx, 1.0, f"{tag}: {self.meta[idx]['artist']}{ver_tag}"))

            # Follow with CLAP sonic neighbors boosted by related_artists & era-guarded
            neighbors = self._rank_from_vector(
                centroid,
                count=14,
                exclude_ids=seen_ids,
                reason="Related / Sonic",
                related_artists=related_low,
                year_min=year_min,
                year_max=year_max,
                version_preference=version_pref,
                client_id=client_id,
            )
            results.extend(neighbors)

            summary = (
                plan["explanation"]
                or f"[{plan['engine']}] Queued {artist_label}{era_label}{ver_label} ({len(artist_indices)} tracks) + related radio flow."
            )
            return {
                "summary": summary,
                "tracks": results,
                "plan": plan,
                "session_active": True,
                "session_label": s_label,
            }

        # No primary artist in library: use LLM's rich acoustic descriptor for CLAP + related_artists boost
        qvec = self.encode_text(plan["sonic_descriptor"])
        with self._lock:
            sess = self._get_session_locked(client_id)
            sess.session_vec = qvec
            sess.session_label = f"Vibe: {raw[:42]}"
            s_label = sess.session_label
        self._save_state()

        tracks = self._rank_from_vector(
            qvec,
            count=16,
            exclude_ids=set(),
            reason="CLAP Vibe Match",
            related_artists=related_low,
            year_min=year_min,
            year_max=year_max,
            version_preference=version_pref,
            client_id=client_id,
        )
        summary = plan["explanation"] or f"[{plan['engine']}] CLAP vibe search: {plan['sonic_descriptor']}"
        return {
            "summary": summary,
            "tracks": tracks,
            "plan": plan,
            "session_active": True,
            "session_label": s_label,
        }

    def _rank_from_vector(
        self,
        vec: np.ndarray,
        count: int = 15,
        exclude_ids: set[int] | None = None,
        reason: str = "Next Vibe",
        related_artists: set[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        version_preference: str = "studio",
        boost_genres: tuple[str, ...] = (),
        penalize_genres: tuple[str, ...] = (),
        client_id: str = "desktop",
    ) -> list[dict[str, Any]]:
        exclude = set(exclude_ids or ())
        rel_set = related_artists or set()
        with self._lock:
            if len(self.meta) == 0:
                return []
            sess = self._get_session_locked(client_id)
            raw_scores = self.mat @ vec
            ranked_scores = raw_scores.copy()

            for i, item in enumerate(self.meta):
                if rel_set:
                    alow = item["artist"].lower()
                    if any(r == alow or (len(r) >= 4 and r in alow) for r in rel_set):
                        ranked_scores[i] += 0.10
                if boost_genres or penalize_genres:
                    glow = (item.get("genre") or "").lower()
                    if glow:
                        if boost_genres and any(bg in glow for bg in boost_genres):
                            ranked_scores[i] += 0.08
                        if penalize_genres and any(pg in glow for pg in penalize_genres):
                            ranked_scores[i] -= 0.22
                if (year_min is not None or year_max is not None) and item["year"]:
                    lo = (year_min - 12) if year_min is not None else 0
                    hi = (year_max + 12) if year_max is not None else 9999
                    if item["year"] < lo or item["year"] > hi:
                        ranked_scores[i] -= 0.16
                if version_preference == "studio" and _version_kind(item["title"], item["album"], item["rel_path"]) == "live":
                    ranked_scores[i] -= 0.04
                elif version_preference == "live" and _version_kind(item["title"], item["album"], item["rel_path"]) == "live":
                    ranked_scores[i] += 0.04

            if sess.vibe_mode == "drift":
                jitter = self.rng.normal(0.0, 0.025, size=raw_scores.shape).astype(np.float32)
                ranked_scores = ranked_scores + jitter
            elif sess.vibe_mode == "explore":
                jitter = self.rng.normal(0.0, 0.065, size=raw_scores.shape).astype(np.float32)
                ranked_scores = ranked_scores + jitter

            recent_artist_set = set(sess.recent_artists)
            recent_id_set = set(sess.recent_ids)
            banned = self.banned_ids
            order = np.argsort(-ranked_scores)

            picked: list[dict[str, Any]] = []
            picked_artists: set[str] = set()
            # First pass enforces artist diversity (unless vibe_mode == 'lock')
            for pass_num in (0, 1):
                for idx_raw in order:
                    if len(picked) >= count:
                        break
                    idx = int(idx_raw)
                    if not self.canonical_mask[idx]:
                        continue
                    item = self.meta[idx]
                    tid = item["id"]
                    if tid in exclude or tid in banned or tid in recent_id_set:
                        continue
                    artist_key = item["artist"].lower()
                    if sess.vibe_mode != "lock" and pass_num == 0:
                        if artist_key in recent_artist_set or artist_key in picked_artists:
                            continue
                    label = reason
                    if rel_set and any(r == artist_key or (len(r) >= 4 and r in artist_key) for r in rel_set):
                        label = f"Related: {item['artist']}"
                    picked.append(self._format_track(idx, float(raw_scores[idx]), label))
                    exclude.add(tid)
                    picked_artists.add(artist_key)
                if len(picked) >= count:
                    break
            return picked

    def next_tracks(
        self, count: int = 15, exclude_ids: set[int] | None = None, client_id: str = "desktop"
    ) -> list[dict[str, Any]]:
        self.reload_if_grown()
        with self._lock:
            if len(self.meta) == 0:
                return []
            sess = self._get_session_locked(client_id)
            locked = sess.locked_artist
            recent_id_set = set(sess.recent_ids)
        if locked:
            indices = self._find_artist_indices([locked])
            if indices:
                excl = set(exclude_ids or ())
                fresh = [idx for idx in indices if self.meta[idx]["id"] not in excl and self.meta[idx]["id"] not in recent_id_set]
                pool = fresh if fresh else [idx for idx in indices if self.meta[idx]["id"] not in excl] or indices
                self.rng.shuffle(pool)
                return [
                    self._format_track(idx, 1.0, f"Locked: {self.meta[idx]['artist']}")
                    for idx in pool[:count]
                ]
        with self._lock:
            sess = self._get_session_locked(client_id)
            if sess.session_vec is None:
                valid = np.flatnonzero(self.canonical_mask)
                if valid.size == 0:
                    return []
                seed_idx = int(self.rng.choice(valid))
                sess.session_vec = self.mat[seed_idx].copy()
                seed_item = self.meta[seed_idx]
                sess.session_label = f"Drift from {seed_item['artist']}"
            vec = sess.session_vec.copy()
        return self._rank_from_vector(
            vec, count=count, exclude_ids=exclude_ids, reason="Vibe Compass", client_id=client_id
        )

    def mark_played(self, track_id: int, client_id: str = "desktop") -> None:
        with self._lock:
            sess = self._get_session_locked(client_id)
            sess.recent_ids.append(int(track_id))
            idx = self.id_to_idx.get(int(track_id))
            if idx is not None:
                sess.recent_artists.append(self.meta[idx]["artist"].lower())
        self._save_state()

    def record_feedback(self, track_id: int, event: str, client_id: str = "desktop") -> dict[str, Any]:
        ev = (event or "").strip().lower()
        tid = int(track_id)
        conn = connect_db(self.db_path)
        try:
            with conn:
                conn.execute(
                    "INSERT INTO feedback (track_id, event, session_id, created_at) VALUES (?, ?, ?, ?)",
                    (tid, ev, self.session_id, _now_iso()),
                )
        finally:
            conn.close()

        replacement: list[dict[str, Any]] = []
        with self._lock:
            sess = self._get_session_locked(client_id)
            sess.recent_ids.append(tid)
            if ev == "ban":
                self.banned_ids.add(tid)
            idx = self.id_to_idx.get(tid)
            if idx is not None:
                tv = self.mat[idx]
                sess.recent_artists.append(self.meta[idx]["artist"].lower())
                if sess.session_vec is None:
                    sess.session_vec = tv.copy() if ev in {"star", "complete"} else _norm(-tv)
                elif ev in {"skip_early", "ban"}:
                    sess.session_vec = _norm(sess.session_vec - 0.45 * tv)
                elif ev in {"star", "complete"}:
                    sess.session_vec = _norm(0.75 * sess.session_vec + 0.25 * tv)
                if sess.session_vec is not None:
                    self._remember_context_vec_locked(sess.session_context, sess.session_vec, sess=sess)
            s_active = sess.session_vec is not None
        self._save_state()

        if ev in {"skip_early", "ban", "skip_mid"}:
            replacement = self.next_tracks(12, exclude_ids={tid}, client_id=client_id)

        return {
            "ok": True,
            "event": ev,
            "track_id": tid,
            "session_active": s_active,
            "replacement_tracks": replacement,
        }

    def get_track_path(self, track_id: int) -> tuple[str, str] | None:
        conn = connect_db(self.db_path)
        try:
            row = conn.execute("SELECT path, ext FROM tracks WHERE id = ?", (int(track_id),)).fetchone()
            if not row:
                return None
            return str(row["path"]), str(row["ext"]).lower()
        finally:
            conn.close()
