"""CPU-only CLAP sonic search, deduplication, skip-driven vibe steering, and DJ command engine."""

from __future__ import annotations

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

BRIDGE_RE = re.compile(r"^\s*(?:hey\s+dj[,\s]+)?(?:bridge|path|segue|from)\s+(.+?)\s+(?:to|into|->)\s+(.+?)\s*$", re.IGNORECASE)
PREFIX_RE = re.compile(
    r"^\s*(?:hey\s+dj[,\s]*|ok\s+dj[,\s]*|dj[,\s]+)?(?:please\s+)?"
    r"(?:play\s+me\s+|play\s+|put\s+on\s+|give\s+me\s+|how\s+about\s+|i\s+want\s+|switch\s+to\s+|queue\s+|try\s+|spin\s+)*"
    r"(?:some\s+|something\s+like\s+|something\s+in\s+the\s+vein\s+of\s+|something\s+|music\s+like\s+|tracks?\s+like\s+|vibe\s+like\s+|like\s+|a\s+little\s+)*",
    re.IGNORECASE,
)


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


class SonicEngine:
    """Manages in-memory CLAP embeddings, CPU text encoding, deduplication, and skip-driven vibe steering."""

    def __init__(
        self,
        db_path: str = "data/library.db",
        hf_cache: str = "data/hf_cache",
        model_id: str = DEFAULT_CLAP_MODEL,
        progress_path: str = "data/embed_progress.json",
    ) -> None:
        self.db_path = db_path
        self.hf_cache = hf_cache
        self.model_id = model_id
        self.progress_path = Path(progress_path)

        self._lock = threading.RLock()
        self._clap_processor: Any = None
        self._clap_model: Any = None

        self.meta: list[dict[str, Any]] = []
        self.mat: np.ndarray = np.zeros((0, 512), dtype=np.float32)
        self.id_to_idx: dict[int, int] = {}
        self.canonical_mask: np.ndarray = np.zeros((0,), dtype=bool)
        self.known_artists: list[str] = []
        self.loaded_count: int = 0
        self.total_tracks: int = 0

        self.session_id: str = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        self.session_vec: np.ndarray | None = None
        self.session_label: str | None = None
        self.vibe_mode: str = "drift"  # "drift" | "lock" | "explore"
        self.recent_ids: deque[int] = deque(maxlen=120)
        self.recent_artists: deque[str] = deque(maxlen=4)
        self.banned_ids: set[int] = set()
        self.rng = np.random.default_rng()

        self._load_banned()
        self.reload_if_grown(force=True)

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
        for item in meta:
            a = item["artist"]
            if a and a != "(Unknown Artist)":
                artist_set.setdefault(a.lower(), a)
        known_artists = sorted(artist_set.values(), key=lambda s: -len(s))

        with self._lock:
            self.meta = meta
            self.mat = mat
            self.id_to_idx = id_to_idx
            self.canonical_mask = mask
            self.known_artists = known_artists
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
        import torch

        processor, model = self._ensure_clap_cpu()
        inputs = processor(text=[text], padding=True, return_tensors="pt")
        with torch.no_grad():
            feats = _extract_feature_tensor(model.get_text_features(**inputs))
        return _norm(feats[0].float().cpu().numpy())

    def get_status(self) -> dict[str, Any]:
        self.reload_if_grown()
        progress: dict[str, Any] = {}
        if self.progress_path.exists():
            try:
                progress = json.loads(self.progress_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                progress = {}
        with self._lock:
            return {
                "total_tracks": self.total_tracks,
                "embedded_loaded": self.loaded_count,
                "unique_canonical": int(self.canonical_mask.sum()),
                "banned_count": len(self.banned_ids),
                "vibe_mode": self.vibe_mode,
                "session_active": self.session_vec is not None,
                "session_label": self.session_label,
                "embed_progress": progress,
            }

    def set_mode(self, mode: str) -> str:
        m = (mode or "").strip().lower()
        if m not in {"drift", "lock", "explore"}:
            raise ValueError("mode must be one of: drift, lock, explore")
        with self._lock:
            self.vibe_mode = m
            return self.vibe_mode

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

    def _bridge_command(self, a_text: str, b_text: str, steps: int = 8) -> dict[str, Any]:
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
            self.session_vec = _norm(0.5 * va + 0.5 * vb)
            self.session_label = f"Bridge: {a_text.strip()} → {b_text.strip()}"

        return {
            "summary": f"Built {len(results)}-track sonic bridge from '{a_text.strip()}' to '{b_text.strip()}'.",
            "tracks": results,
            "session_active": True,
            "session_label": self.session_label,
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
        exact: list[int] = []
        partial: list[int] = []
        for idx, item in enumerate(self.meta):
            if not self.canonical_mask[idx] or item["id"] in self.banned_ids:
                continue
            alow = item["artist"].lower()
            if any(alow == t for t in targets):
                exact.append(idx)
            elif any(t in alow for t in targets if len(t) >= 4):
                partial.append(idx)
        return exact if exact else partial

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

    def handle_command(
        self,
        text: str,
        now_playing: dict[str, Any] | None = None,
        alt_text: str | None = None,
    ) -> dict[str, Any]:
        self.reload_if_grown()
        raw = (text or "").strip()
        if not raw:
            return {
                "summary": "Fresh picks from your library.",
                "tracks": self.next_tracks(15),
                "session_active": self.session_vec is not None,
                "session_label": self.session_label,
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

        plan = interpret_request(raw, known_artists, now_playing=now_playing, alt_text=alt_text)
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
            return {
                "summary": plan["explanation"] or default_summary,
                "control_action": intent,
                "tracks": [],
                "plan": plan,
                "session_active": self.session_vec is not None,
                "session_label": self.session_label,
            }

        if intent == "bridge" and plan.get("bridge_from") and plan.get("bridge_to"):
            res = self._bridge_command(str(plan["bridge_from"]), str(plan["bridge_to"]))
            res["plan"] = plan
            return res

        # Intent == "play": Tier 1 (preferred hit tracks) -> Tier 2 (album/era) -> Tier 3 (related artists + CLAP)
        artist_indices = self._find_artist_indices(plan["artists"])
        year_min = plan["year_min"]
        year_max = plan["year_max"]
        version_pref = plan.get("version_preference", "studio")
        related_low = {a.lower() for a in plan["related_artists"]}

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
                self.session_vec = centroid
                self.session_label = f"{artist_label}{era_label}{ver_label}"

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
                "session_label": self.session_label,
            }

        # No primary artist in library: use LLM's rich acoustic descriptor for CLAP + related_artists boost
        qvec = self.encode_text(plan["sonic_descriptor"])
        with self._lock:
            self.session_vec = qvec
            self.session_label = f"Vibe: {raw[:42]}"

        tracks = self._rank_from_vector(
            qvec,
            count=16,
            exclude_ids=set(),
            reason="CLAP Vibe Match",
            related_artists=related_low,
            year_min=year_min,
            year_max=year_max,
            version_preference=version_pref,
        )
        summary = plan["explanation"] or f"[{plan['engine']}] CLAP vibe search: {plan['sonic_descriptor']}"
        return {
            "summary": summary,
            "tracks": tracks,
            "plan": plan,
            "session_active": True,
            "session_label": self.session_label,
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
    ) -> list[dict[str, Any]]:
        exclude = set(exclude_ids or ())
        rel_set = related_artists or set()
        with self._lock:
            if len(self.meta) == 0:
                return []
            raw_scores = self.mat @ vec
            ranked_scores = raw_scores.copy()

            for i, item in enumerate(self.meta):
                if rel_set:
                    alow = item["artist"].lower()
                    if any(r == alow or (len(r) >= 4 and r in alow) for r in rel_set):
                        ranked_scores[i] += 0.14
                if (year_min is not None or year_max is not None) and item["year"]:
                    lo = (year_min - 12) if year_min is not None else 0
                    hi = (year_max + 12) if year_max is not None else 9999
                    if item["year"] < lo or item["year"] > hi:
                        ranked_scores[i] -= 0.16
                if version_preference == "studio" and _version_kind(item["title"], item["album"], item["rel_path"]) == "live":
                    ranked_scores[i] -= 0.04
                elif version_preference == "live" and _version_kind(item["title"], item["album"], item["rel_path"]) == "live":
                    ranked_scores[i] += 0.04

            if self.vibe_mode == "drift":
                jitter = self.rng.normal(0.0, 0.025, size=raw_scores.shape).astype(np.float32)
                ranked_scores = ranked_scores + jitter
            elif self.vibe_mode == "explore":
                jitter = self.rng.normal(0.0, 0.065, size=raw_scores.shape).astype(np.float32)
                ranked_scores = ranked_scores + jitter

            recent_artist_set = set(self.recent_artists)
            recent_id_set = set(self.recent_ids)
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
                    if self.vibe_mode != "lock" and pass_num == 0:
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

    def next_tracks(self, count: int = 15, exclude_ids: set[int] | None = None) -> list[dict[str, Any]]:
        self.reload_if_grown()
        with self._lock:
            if len(self.meta) == 0:
                return []
            if self.session_vec is None:
                valid = np.flatnonzero(self.canonical_mask)
                if valid.size == 0:
                    return []
                seed_idx = int(self.rng.choice(valid))
                self.session_vec = self.mat[seed_idx].copy()
                seed_item = self.meta[seed_idx]
                self.session_label = f"Drift from {seed_item['artist']}"
            vec = self.session_vec.copy()
        return self._rank_from_vector(vec, count=count, exclude_ids=exclude_ids, reason="Vibe Compass")

    def mark_played(self, track_id: int) -> None:
        with self._lock:
            self.recent_ids.append(int(track_id))
            idx = self.id_to_idx.get(int(track_id))
            if idx is not None:
                self.recent_artists.append(self.meta[idx]["artist"].lower())

    def record_feedback(self, track_id: int, event: str) -> dict[str, Any]:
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
            self.recent_ids.append(tid)
            if ev == "ban":
                self.banned_ids.add(tid)
            idx = self.id_to_idx.get(tid)
            if idx is not None:
                tv = self.mat[idx]
                self.recent_artists.append(self.meta[idx]["artist"].lower())
                if self.session_vec is None:
                    self.session_vec = tv.copy() if ev in {"star", "complete"} else _norm(-tv)
                elif ev in {"skip_early", "ban"}:
                    self.session_vec = _norm(self.session_vec - 0.45 * tv)
                elif ev in {"star", "complete"}:
                    self.session_vec = _norm(0.75 * self.session_vec + 0.25 * tv)

        if ev in {"skip_early", "ban", "skip_mid"}:
            replacement = self.next_tracks(12, exclude_ids={tid})

        return {
            "ok": True,
            "event": ev,
            "track_id": tid,
            "session_active": self.session_vec is not None,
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
