"""Amazon Alexa Custom AudioPlayer skill backend for NeedleDrop.

Features:
- Full Amazon Alexa webhook verification (SignatureCertChainUrl validation, X.509 chain &
  SAN check against echo-api.amazon.com, RSA signature verification, +/-150s timestamp check,
  and exact Skill ID check via NEEDLEDROP_ALEXA_SKILL_ID).
- Short-lived HMAC-SHA256 signed URLs for 160 kbps MP3 streaming and album artwork so Alexa's
  media player can fetch audio/art without browser cookies.
- Full AudioPlayer playback lifecycle (Launch, CommandIntent, dedicated intents, Pause/Resume/
  Stop/Next/Previous/StartOver/ShuffleOn, PlaybackStarted, PlaybackNearlyFinished ENQUEUE,
  PlaybackStopped, PlaybackFinished, PlaybackFailed).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import posixpath
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable

from server.transcode import (
    ALEXA_PASSTHROUGH_EXTS,
    get_mobile_audio_path,
    is_mobile_audio_cached,
    prefetch_mobile_audio,
)

CERT_CACHE_MAX = 16
CERT_CACHE_TTL_SEC = 3600.0
TIMESTAMP_TOLERANCE_SEC = 150.0
STREAM_URL_TTL_SEC = 1800
ART_URL_TTL_SEC = 3600

_cert_cache_lock = threading.Lock()
_cert_cache: dict[str, tuple[float, bytes]] = {}
_ca_store_lock = threading.Lock()
_ca_certs_cache: list[Any] | None = None


def _header_get(headers: Any, name: str) -> str:
    target = name.lower()
    for k, v in headers.items():
        if str(k).lower() == target:
            return str(v or "").strip()
    return ""


def _parse_iso_utc(ts_str: str) -> datetime:
    s = (ts_str or "").strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def validate_cert_chain_url(url: str) -> bool:
    """Validate Alexa SignatureCertChainUrl per Amazon spec."""
    if not url:
        return False
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if (parsed.hostname or "").lower() != "s3.amazonaws.com":
        return False
    if parsed.port not in (None, 443):
        return False
    norm_path = posixpath.normpath(parsed.path or "")
    return norm_path.startswith("/echo.api/")


def _fetch_cert_chain_pem(url: str) -> bytes:
    now = time.monotonic()
    with _cert_cache_lock:
        hit = _cert_cache.get(url)
        if hit is not None and (now - hit[0]) < CERT_CACHE_TTL_SEC:
            return hit[1]
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        pem = resp.read(256 * 1024)
    if not pem:
        raise ValueError("Empty certificate chain response")
    with _cert_cache_lock:
        if len(_cert_cache) >= CERT_CACHE_MAX:
            oldest = min(_cert_cache.items(), key=lambda kv: kv[1][0])[0]
            _cert_cache.pop(oldest, None)
        _cert_cache[url] = (now, pem)
    return pem


def _get_trusted_cas() -> list[Any]:
    global _ca_certs_cache
    with _ca_store_lock:
        if _ca_certs_cache is not None:
            return _ca_certs_cache
        import certifi
        from cryptography import x509

        pem_bytes = open(certifi.where(), "rb").read()
        _ca_certs_cache = x509.load_pem_x509_certificates(pem_bytes)
        return _ca_certs_cache


def _verify_cert_signed_by(child: Any, issuer: Any) -> bool:
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519, ed448, padding, rsa

    pub = issuer.public_key()
    try:
        if isinstance(pub, rsa.RSAPublicKey):
            pub.verify(child.signature, child.tbs_certificate_bytes, padding.PKCS1v15(), child.signature_hash_algorithm)
        elif isinstance(pub, ec.EllipticCurvePublicKey):
            pub.verify(child.signature, child.tbs_certificate_bytes, ec.ECDSA(child.signature_hash_algorithm))
        elif isinstance(pub, (ed25519.Ed25519PublicKey, ed448.Ed448PublicKey)):
            pub.verify(child.signature, child.tbs_certificate_bytes)
        else:
            return False
        return True
    except Exception:  # noqa: BLE001
        return False


def verify_cert_chain_and_signature(
    cert_chain_pem: bytes,
    raw_body: bytes,
    sig_256_b64: str = "",
    sig_1_b64: str = "",
    trusted_cas: list[Any] | None = None,
    now_utc: datetime | None = None,
) -> tuple[bool, str]:
    """Verify Amazon X.509 cert chain (leaf validity, SAN, chain to CA) and RSA signature over raw_body."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding, rsa
    from cryptography.x509.oid import ExtensionOID

    certs = x509.load_pem_x509_certificates(cert_chain_pem)
    if not certs:
        return False, "No certificates found in chain"

    now = now_utc or datetime.now(timezone.utc)
    leaf = certs[0]
    not_before = leaf.not_valid_before_utc
    not_after = leaf.not_valid_after_utc
    if not (not_before <= now <= not_after):
        return False, "Alexa signing certificate is expired or not yet valid"

    try:
        san = leaf.extensions.get_extension_for_oid(ExtensionOID.SUBJECT_ALTERNATIVE_NAME).value
        dns_names = [str(n).lower() for n in san.get_values_for_type(x509.DNSName)]
    except x509.ExtensionNotFound:
        dns_names = []
    if "echo-api.amazon.com" not in dns_names:
        return False, "Certificate SAN does not include echo-api.amazon.com"

    # Verify each certificate in the chain is signed by the next
    for idx in range(len(certs) - 1):
        child, issuer = certs[idx], certs[idx + 1]
        if child.issuer != issuer.subject:
            return False, "Certificate chain issuer/subject mismatch"
        c_nb = issuer.not_valid_before_utc
        c_na = issuer.not_valid_after_utc
        if not (c_nb <= now <= c_na):
            return False, "Intermediate certificate is expired or not yet valid"
        if not _verify_cert_signed_by(child, issuer):
            return False, "Certificate chain signature invalid"

    # Verify top cert in chain is issued by a trusted CA (or is itself a trusted root)
    top = certs[-1]
    cas = trusted_cas if trusted_cas is not None else _get_trusted_cas()
    ca_ok = False
    for ca in cas:
        if top.subject == ca.subject and _verify_cert_signed_by(top, ca):
            ca_ok = True
            break
        if top.issuer == ca.subject and _verify_cert_signed_by(top, ca):
            ca_ok = True
            break
    if not ca_ok:
        return False, "Certificate chain root is not trusted"

    # Verify RSA request body signature
    pub = leaf.public_key()
    if not isinstance(pub, rsa.RSAPublicKey):
        return False, "Alexa leaf certificate is not RSA"

    try:
        if sig_256_b64:
            sig = base64.b64decode(sig_256_b64)
            pub.verify(sig, raw_body, padding.PKCS1v15(), hashes.SHA256())
        elif sig_1_b64:
            sig = base64.b64decode(sig_1_b64)
            pub.verify(sig, raw_body, padding.PKCS1v15(), hashes.SHA1())
        else:
            return False, "Missing Alexa request signature header"
    except Exception:  # noqa: BLE001
        return False, "Invalid Alexa request signature"

    return True, "ok"


def _extract_skill_id(payload: dict[str, Any]) -> str:
    sess_app = ((payload.get("session") or {}).get("application") or {}).get("applicationId")
    if sess_app:
        return str(sess_app).strip()
    sys_app = (((payload.get("context") or {}).get("System") or {}).get("application") or {}).get("applicationId")
    return str(sys_app or "").strip()


def verify_alexa_request(
    headers: Any,
    raw_body: bytes,
    payload: dict[str, Any],
    is_proxied: bool,
    expected_skill_id: str | None = None,
    cert_fetcher: Callable[[str], bytes] | None = None,
    trusted_cas: list[Any] | None = None,
    now_utc: datetime | None = None,
) -> tuple[bool, int, str]:
    """Verify incoming Alexa webhook request. Returns (ok, http_status, reason)."""
    skill_id = _extract_skill_id(payload)
    expected = (
        expected_skill_id
        if expected_skill_id is not None
        else os.environ.get("NEEDLEDROP_ALEXA_SKILL_ID", "")
    ).strip()

    if not is_proxied:
        if expected and skill_id and skill_id != expected:
            return False, 403, "Skill ID mismatch"
        return True, 200, "loopback"

    if not expected:
        print(f"[alexa] Rejected: set NEEDLEDROP_ALEXA_SKILL_ID={skill_id or '<your-skill-id>'} in .env", flush=True)
        return False, 403, "NEEDLEDROP_ALEXA_SKILL_ID not configured"
    if not skill_id or skill_id != expected:
        return False, 403, "Skill ID mismatch"

    ts_raw = str(((payload.get("request") or {}).get("timestamp")) or "").strip()
    if not ts_raw:
        return False, 400, "Missing request timestamp"
    try:
        req_ts = _parse_iso_utc(ts_raw)
    except ValueError:
        return False, 400, "Invalid request timestamp"
    now = now_utc or datetime.now(timezone.utc)
    if abs((now - req_ts).total_seconds()) > TIMESTAMP_TOLERANCE_SEC:
        return False, 400, "Request timestamp outside tolerance window"

    cert_url = _header_get(headers, "signaturecertchainurl")
    sig_256 = _header_get(headers, "signature-256")
    sig_1 = _header_get(headers, "signature")
    if not cert_url or (not sig_256 and not sig_1):
        return False, 403, "Missing Alexa signature headers"
    if not validate_cert_chain_url(cert_url):
        return False, 403, "Invalid SignatureCertChainUrl"

    try:
        pem = (cert_fetcher or _fetch_cert_chain_pem)(cert_url)
    except Exception as exc:  # noqa: BLE001
        return False, 403, f"Certificate fetch failed: {type(exc).__name__}"

    ok, reason = verify_cert_chain_and_signature(
        pem,
        raw_body,
        sig_256_b64=sig_256,
        sig_1_b64=sig_1,
        trusted_cas=trusted_cas,
        now_utc=now,
    )
    if not ok:
        return False, 403, reason
    return True, 200, "ok"


def sign_media_token(signing_key: bytes, scope: str, item_key: str, exp: int) -> str:
    msg = f"alexa:{scope}:{item_key}:{int(exp)}".encode("utf-8")
    return hmac.new(signing_key, msg, hashlib.sha256).hexdigest()[:32]


def verify_media_token(signing_key: bytes, scope: str, item_key: str, exp: int | str, sig: str) -> bool:
    try:
        exp_int = int(exp)
    except (TypeError, ValueError):
        return False
    if exp_int < int(time.time()) or not sig:
        return False
    expected = sign_media_token(signing_key, scope, item_key, exp_int)
    return hmac.compare_digest(expected, str(sig).strip())


def resolve_alexa_base_url(headers: Any) -> str:
    env_base = os.environ.get("NEEDLEDROP_ALEXA_BASE_URL", "").strip().rstrip("/")
    if env_base:
        return env_base
    host = _header_get(headers, "x-forwarded-host").split(",", 1)[0].strip() or _header_get(headers, "host")
    if ":" in host:
        h, p = host.rsplit(":", 1)
        if p in {"8443", "443"}:
            host = h
    if not host:
        host = "127.0.0.1:8787"
        return f"http://{host}"
    proto = _header_get(headers, "x-forwarded-proto").split(",", 1)[0].strip().lower()
    scheme = "https" if (proto == "https" or not host.startswith(("127.0.0.1", "localhost"))) else "http"
    return f"{scheme}://{host}"


def _track_kind_and_id(track: dict[str, Any]) -> tuple[str, str]:
    if track.get("is_generated") and track.get("gen_id"):
        return "gen", str(track["gen_id"])
    if track.get("is_favorite") and track.get("fav_id"):
        return "fav", str(track["fav_id"])
    return "lib", str(track.get("id"))


def _speech(text: str) -> dict[str, Any]:
    return {"type": "PlainText", "text": text}


def _response(
    directives: list[dict[str, Any]] | None = None,
    say: str | None = None,
    reprompt: str | None = None,
    end_session: bool = True,
) -> dict[str, Any]:
    resp: dict[str, Any] = {"shouldEndSession": end_session}
    if say:
        text = say.strip()
        if "needledrop" not in text.lower():
            text = f"NeedleDrop. {text}"
        resp["outputSpeech"] = _speech(text)
    if reprompt:
        resp["reprompt"] = {"outputSpeech": _speech(reprompt)}
    if directives:
        resp["directives"] = directives
    return {"version": "1.0", "response": resp}


MAX_ALEXA_DEVICES = 32


def _extract_device_id(payload: dict[str, Any]) -> str:
    dev = (((payload.get("context") or {}).get("System") or {}).get("device") or {}).get("deviceId")
    return str(dev or "").strip()


def _device_client_id(device_id: str) -> str:
    if not device_id:
        return "alexa"
    digest = hashlib.sha256(device_id.encode("utf-8")).hexdigest()[:12]
    return f"alexa:{digest}"


class AlexaDeviceState:
    """Isolated playback state for a single physical Echo device."""

    def __init__(self, client_id: str) -> None:
        self.client_id = client_id
        self.queue: list[dict[str, Any]] = []
        self.current_idx: int = -1
        self.current_track: dict[str, Any] | None = None
        self.offset_ms: int = 0
        self.history: list[dict[str, Any]] = []
        self.token_map: dict[str, dict[str, Any]] = {}
        self.epoch: int = 0
        self.loop_track: bool = False


class AlexaSkillHandler:
    """Stateful AudioPlayer session controller bridging Alexa intents to NeedleDrop."""

    def __init__(
        self,
        sonic: Any,
        generator: Any,
        auth_mgr: Any,
        log_issue_fn: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.sonic = sonic
        self.generator = generator
        self.auth_mgr = auth_mgr
        self.log_issue_fn = log_issue_fn
        self.client_id = "alexa"

        self._lock = threading.RLock()
        self._devices: dict[str, AlexaDeviceState] = {"alexa": AlexaDeviceState("alexa")}

    def _get_device(self, payload: dict[str, Any]) -> AlexaDeviceState:
        cid = _device_client_id(_extract_device_id(payload))
        with self._lock:
            dev = self._devices.get(cid)
            if dev is not None:
                self._devices.pop(cid, None)
                self._devices[cid] = dev
                return dev
            dev = AlexaDeviceState(cid)
            self._devices[cid] = dev
            while len(self._devices) > MAX_ALEXA_DEVICES:
                victim = next((k for k in self._devices if k != "alexa"), None)
                if victim is None:
                    break
                self._devices.pop(victim, None)
            return dev

    @property
    def queue(self) -> list[dict[str, Any]]:
        return self._devices["alexa"].queue

    @queue.setter
    def queue(self, val: list[dict[str, Any]]) -> None:
        self._devices["alexa"].queue = val

    @property
    def current_idx(self) -> int:
        return self._devices["alexa"].current_idx

    @current_idx.setter
    def current_idx(self, val: int) -> None:
        self._devices["alexa"].current_idx = val

    @property
    def current_track(self) -> dict[str, Any] | None:
        return self._devices["alexa"].current_track

    @current_track.setter
    def current_track(self, val: dict[str, Any] | None) -> None:
        self._devices["alexa"].current_track = val

    @property
    def offset_ms(self) -> int:
        return self._devices["alexa"].offset_ms

    @offset_ms.setter
    def offset_ms(self, val: int) -> None:
        self._devices["alexa"].offset_ms = val

    @property
    def history(self) -> list[dict[str, Any]]:
        return self._devices["alexa"].history

    @history.setter
    def history(self, val: list[dict[str, Any]]) -> None:
        self._devices["alexa"].history = val

    @property
    def token_map(self) -> dict[str, dict[str, Any]]:
        return self._devices["alexa"].token_map

    @token_map.setter
    def token_map(self, val: dict[str, dict[str, Any]]) -> None:
        self._devices["alexa"].token_map = val

    @property
    def epoch(self) -> int:
        return self._devices["alexa"].epoch

    @epoch.setter
    def epoch(self, val: int) -> None:
        self._devices["alexa"].epoch = val

    @property
    def loop_track(self) -> bool:
        return self._devices["alexa"].loop_track

    @loop_track.setter
    def loop_track(self, val: bool) -> None:
        self._devices["alexa"].loop_track = val

    def _signed_stream_url(self, track: dict[str, Any], base_url: str) -> str:
        kind, item_id = _track_kind_and_id(track)
        exp = int(time.time()) + STREAM_URL_TTL_SEC
        item_key = f"{kind}:{item_id}"
        sig = sign_media_token(self.auth_mgr.signing_key, "stream", item_key, exp)
        return f"{base_url}/alexa/stream/{kind}/{urllib.parse.quote(item_id, safe='')}?exp={exp}&sig={sig}"

    def _signed_art_url(self, track: dict[str, Any], base_url: str) -> str:
        kind, item_id = _track_kind_and_id(track)
        art_id = item_id if kind == "lib" else "default"
        exp = int(time.time()) + ART_URL_TTL_SEC
        sig = sign_media_token(self.auth_mgr.signing_key, "art", art_id, exp)
        return f"{base_url}/alexa/art/{urllib.parse.quote(art_id, safe='')}?exp={exp}&sig={sig}"

    def _make_token(self, dev: AlexaDeviceState, track: dict[str, Any]) -> str:
        kind, item_id = _track_kind_and_id(track)
        with self._lock:
            dev.epoch += 1
            tok = f"nd:{dev.epoch}:{kind}:{item_id}"
            dev.token_map[tok] = track
            if len(dev.token_map) > 40:
                oldest = next(iter(dev.token_map))
                dev.token_map.pop(oldest, None)
            return tok

    def _resolve_track_path(self, track: dict[str, Any]) -> tuple[str, str, str] | None:
        kind, item_id = _track_kind_and_id(track)
        if kind == "gen":
            found = self.generator.get_audio_path(item_id)
            return (f"gen_{item_id}", found[0], found[1]) if found else None
        if kind == "fav":
            found = self.generator.get_favorite_audio_path(item_id)
            return (f"fav_{item_id}", found[0], found[1]) if found else None
        try:
            tid = int(item_id)
        except (TypeError, ValueError):
            return None
        found = self.sonic.get_track_path(tid)
        return (str(tid), found[0], found[1]) if found else None

    def _prewarm_track_and_ahead(self, track: dict[str, Any], ahead: list[dict[str, Any]]) -> None:
        resolved = self._resolve_track_path(track)
        if resolved is not None:
            cache_key, path_str, ext = resolved
            if not is_mobile_audio_cached(cache_key, ext, passthrough_exts=ALEXA_PASSTHROUGH_EXTS):
                def _warm_current(ck: str = cache_key, sp: str = path_str, sx: str = ext) -> None:
                    try:
                        get_mobile_audio_path(ck, sp, sx, passthrough_exts=ALEXA_PASSTHROUGH_EXTS)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[alexa] Prewarm failed for {ck}: {exc}", flush=True)

                threading.Thread(
                    target=_warm_current,
                    name=f"nd-alexa-warm-{cache_key}",
                    daemon=True,
                ).start()
        for nxt in ahead[:2]:
            r_nxt = self._resolve_track_path(nxt)
            if r_nxt is not None:
                try:
                    prefetch_mobile_audio(
                        r_nxt[0], r_nxt[1], r_nxt[2], passthrough_exts=ALEXA_PASSTHROUGH_EXTS
                    )
                except Exception:  # noqa: BLE001
                    pass

    def _make_play_directive(
        self,
        dev: AlexaDeviceState,
        track: dict[str, Any],
        base_url: str,
        play_behavior: str = "REPLACE_ALL",
        offset_ms: int = 0,
        expected_prev_token: str | None = None,
    ) -> dict[str, Any]:
        token = self._make_token(dev, track)
        stream: dict[str, Any] = {
            "url": self._signed_stream_url(track, base_url),
            "token": token,
            "offsetInMilliseconds": max(0, int(offset_ms or 0)),
        }
        if play_behavior == "ENQUEUE" and expected_prev_token:
            stream["expectedPreviousToken"] = expected_prev_token
        art_url = self._signed_art_url(track, base_url)
        img_obj = {"sources": [{"url": art_url}]}
        meta = {
            "title": str(track.get("title") or "Untitled")[:100],
            "subtitle": str(track.get("artist") or "NeedleDrop")[:100],
            "art": img_obj,
            "backgroundImage": img_obj,
        }
        return {
            "type": "AudioPlayer.Play",
            "playBehavior": play_behavior,
            "audioItem": {"stream": stream, "metadata": meta},
        }

    def _context_offset_ms(self, dev: AlexaDeviceState, payload: dict[str, Any]) -> int:
        ap = (payload.get("context") or {}).get("AudioPlayer") or {}
        if ap.get("offsetInMilliseconds") is not None:
            try:
                return max(0, int(ap["offsetInMilliseconds"]))
            except (TypeError, ValueError):
                pass
        with self._lock:
            return dev.offset_ms

    def _insert_pending_ai_up_next(self, dev: AlexaDeviceState) -> None:
        pending = self.generator.get_pending_tracks(client_id=dev.client_id)
        if not pending:
            return
        with self._lock:
            cur_gen = dev.current_track.get("gen_id") if dev.current_track else None
            existing = {t.get("gen_id") for t in dev.queue if t and t.get("gen_id")}
            pos = max(0, dev.current_idx + 1) if dev.current_track else 0
            while pos < len(dev.queue) and dev.queue[pos] and dev.queue[pos].get("is_generated"):
                pos += 1
            for tr in pending:
                gid = tr.get("gen_id")
                if not gid or gid == cur_gen or gid in existing:
                    continue
                dev.queue.insert(pos, tr)
                existing.add(gid)
                pos += 1

    def _play_queue_head(
        self, dev: AlexaDeviceState, tracks: list[dict[str, Any]], base_url: str, say: str | None
    ) -> dict[str, Any]:
        if not tracks:
            return _response(
                say="I couldn't find any matching tracks in your library. Try another artist, song, or mood.",
                reprompt="Say play followed by an artist, song, or mood.",
                end_session=False,
            )
        with self._lock:
            if dev.current_track:
                dev.history.append(dev.current_track)
                if len(dev.history) > 50:
                    dev.history.pop(0)
            dev.queue = list(tracks)
            dev.current_idx = 0
            dev.current_track = dev.queue[0]
            dev.offset_ms = 0
            dev.loop_track = False
            cur = dev.current_track
            ahead = dev.queue[1:3]
        self._prewarm_track_and_ahead(cur, ahead)
        directive = self._make_play_directive(dev, cur, base_url, play_behavior="REPLACE_ALL", offset_ms=0)
        return _response(directives=[directive], say=say, end_session=True)

    def _resume_current_at(
        self, dev: AlexaDeviceState, base_url: str, offset_ms: int, say: str | None = None
    ) -> dict[str, Any]:
        with self._lock:
            cur = dev.current_track
            ahead = dev.queue[dev.current_idx + 1 : dev.current_idx + 3] if dev.current_idx >= 0 else dev.queue[:2]
        if not cur:
            return self._handle_launch(dev, base_url)
        self._prewarm_track_and_ahead(cur, ahead)
        directive = self._make_play_directive(dev, cur, base_url, play_behavior="REPLACE_ALL", offset_ms=offset_ms)
        return _response(directives=[directive], say=say, end_session=True)

    def _handle_launch(self, dev: AlexaDeviceState, base_url: str) -> dict[str, Any]:
        with self._lock:
            cur = dev.current_track
            resume_ms = dev.offset_ms
        if cur and resume_ms > 5000:
            say = f"Resuming {cur.get('title')} by {cur.get('artist')}."
            return self._resume_current_at(dev, base_url, resume_ms, say=say)
        tracks = self.sonic.next_tracks(20, client_id=dev.client_id)
        if not tracks:
            res = self.sonic.start_freeform(20, client_id=dev.client_id)
            tracks = res.get("tracks") or []
        if not tracks:
            return _response(
                say="Your NeedleDrop library looks empty.",
                reprompt="Say play followed by an artist, song, or mood.",
                end_session=False,
            )
        first = tracks[0]
        say = f"NeedleDrop. Playing {first.get('title')} by {first.get('artist')}."
        return self._play_queue_head(dev, tracks, base_url, say=say)

    def _handle_stop_ai(
        self, dev: AlexaDeviceState, payload: dict[str, Any], base_url: str
    ) -> dict[str, Any]:
        self.generator.stop_radio("user_stop", client_id=dev.client_id)
        with self._lock:
            cur = dev.current_track
            dev.queue = [t for t in dev.queue if not (t and t.get("is_generated") and not t.get("is_favorite"))]
            was_ai = bool(cur and cur.get("is_generated") and not cur.get("is_favorite"))
            tracks = list(dev.queue)
        if was_ai:
            if not tracks:
                tracks = self.sonic.next_tracks(15, client_id=dev.client_id)
            return self._play_queue_head(dev, tracks, base_url, say="Back to your library.")
        return self._resume_current_at(dev, base_url, self._context_offset_ms(dev, payload), say="Stopped AI radio.")

    def _handle_lock_artist(
        self, dev: AlexaDeviceState, target: str | None, payload: dict[str, Any], base_url: str
    ) -> dict[str, Any]:
        with self._lock:
            cur = dev.current_track
        pick = (target or "").strip() or (
            str(cur.get("artist")).strip() if cur and not cur.get("is_generated") and cur.get("artist") else ""
        )
        if not pick:
            return _response(
                say="Play a song or say an artist name to lock.",
                reprompt="Say play followed by an artist, song, or mood.",
                end_session=False,
            )
        res = self.sonic.set_artist_lock(pick, client_id=dev.client_id)
        locked = res.get("locked_artist")
        if not locked:
            return _response(
                say=res.get("summary") or f"I couldn't find {pick}.",
                reprompt="Say play followed by an artist, song, or mood.",
                end_session=False,
            )
        same_artist = bool(
            cur and not cur.get("is_generated") and str(cur.get("artist") or "").strip().lower() == locked.lower()
        )
        if same_artist and cur is not None:
            upcoming = [t for t in (res.get("tracks") or []) if str(t.get("id")) != str(cur.get("id"))]
            with self._lock:
                dev.queue = [cur, *upcoming]
                dev.current_idx = 0
            return self._resume_current_at(dev, base_url, self._context_offset_ms(dev, payload), say=f"Locked to {locked}.")
        return self._play_queue_head(dev, res.get("tracks") or [], base_url, say=f"Locked to {locked}.")

    def _handle_unlock_artist(
        self, dev: AlexaDeviceState, payload: dict[str, Any], base_url: str
    ) -> dict[str, Any]:
        self.sonic.set_artist_lock(None, client_id=dev.client_id)
        return self._resume_current_at(dev, base_url, self._context_offset_ms(dev, payload), say="Artist lock cleared.")

    def _handle_star(
        self, dev: AlexaDeviceState, payload: dict[str, Any], base_url: str
    ) -> dict[str, Any]:
        with self._lock:
            cur = dev.current_track
        if not cur:
            return _response(say="Nothing is playing right now.", end_session=True)
        if cur.get("is_generated") and cur.get("gen_id"):
            self.generator.keep_track(str(cur["gen_id"]))
            say = f"Saved {cur.get('title') or 'AI track'} to favorites."
        elif not cur.get("is_favorite") and cur.get("id") is not None:
            self.sonic.record_feedback(int(cur["id"]), "star", client_id=dev.client_id)
            say = f"Starred {cur.get('title') or 'track'}."
        else:
            say = "Already saved."
        return self._resume_current_at(dev, base_url, self._context_offset_ms(dev, payload), say=say)

    def _handle_riff(
        self,
        dev: AlexaDeviceState,
        plan: dict[str, Any] | None,
        query: str,
        payload: dict[str, Any],
        base_url: str,
    ) -> dict[str, Any]:
        with self._lock:
            cur = dev.current_track
        after_cur = cur is not None
        p = plan or {}
        prompt = p.get("gen_prompt") or p.get("sonic_descriptor") or f"instrumental groove inspired by {cur.get('genre', '') if cur else ''} {query}".strip()
        title = p.get("gen_title") or (f"Riff: {cur.get('title')}" if cur and cur.get("title") else "AI Riff")
        res = self.generator.start_generation(
            prompt=prompt,
            title=title,
            instrumental=p.get("instrumental", True) is not False,
            duration_sec=int(p.get("duration_sec") or 90),
            explicit_duration=bool(p.get("explicit_duration")),
            continuous=True,
            after_current=after_cur,
            client_id=dev.client_id,
        )
        if not res.get("ok"):
            return _response(say=res.get("error") or "AI generator is unavailable.", end_session=True)
        if after_cur:
            return self._resume_current_at(
                dev,
                base_url,
                self._context_offset_ms(dev, payload),
                say=f"Riffing {title} up next while this song finishes.",
            )
        return _response(say=f"Starting {title}. Ask me for next in about a minute.", end_session=True)

    def _handle_next(
        self, dev: AlexaDeviceState, payload: dict[str, Any], base_url: str
    ) -> dict[str, Any]:
        self._insert_pending_ai_up_next(dev)
        offset = self._context_offset_ms(dev, payload)
        with self._lock:
            cur = dev.current_track
            nxt_idx = dev.current_idx + 1
            nxt = dev.queue[nxt_idx] if 0 <= nxt_idx < len(dev.queue) else None
        if cur:
            if cur.get("is_generated") and cur.get("gen_id"):
                self.generator.trash_track(str(cur["gen_id"]))
            elif not cur.get("is_favorite") and cur.get("id") is not None:
                ev = "skip_early" if offset < 20000 else "skip_mid"
                self.sonic.record_feedback(int(cur["id"]), ev, client_id=dev.client_id)
        if nxt is None:
            fresh = self.sonic.next_tracks(15, client_id=dev.client_id)
            if not fresh:
                return _response(say="No more tracks available.", end_session=True)
            return self._play_queue_head(dev, fresh, base_url, say=None)
        with self._lock:
            if cur:
                dev.history.append(cur)
                if len(dev.history) > 50:
                    dev.history.pop(0)
            dev.current_idx = nxt_idx
            dev.current_track = nxt
            dev.offset_ms = 0
            dev.loop_track = False
            ahead = dev.queue[nxt_idx + 1 : nxt_idx + 3]
        self._prewarm_track_and_ahead(nxt, ahead)
        directive = self._make_play_directive(dev, nxt, base_url, play_behavior="REPLACE_ALL", offset_ms=0)
        return _response(directives=[directive], end_session=True)

    def _handle_previous(
        self, dev: AlexaDeviceState, payload: dict[str, Any], base_url: str
    ) -> dict[str, Any]:
        offset = self._context_offset_ms(dev, payload)
        with self._lock:
            cur = dev.current_track
            prev = dev.history.pop() if dev.history else None
        if cur and offset > 5000:
            return self._resume_current_at(dev, base_url, 0)
        if not prev:
            return self._resume_current_at(dev, base_url, 0)
        with self._lock:
            dev.current_track = prev
            dev.offset_ms = 0
            ahead = dev.queue[max(0, dev.current_idx) : max(0, dev.current_idx) + 2]
        self._prewarm_track_and_ahead(prev, ahead)
        directive = self._make_play_directive(dev, prev, base_url, play_behavior="REPLACE_ALL", offset_ms=0)
        return _response(directives=[directive], end_session=True)

    def _handle_command_text(
        self, dev: AlexaDeviceState, query: str, payload: dict[str, Any], base_url: str
    ) -> dict[str, Any]:
        q = (query or "").strip()
        if not q:
            return self._handle_launch(dev, base_url)
        with self._lock:
            cur = dev.current_track
        res = self.sonic.handle_command(q, now_playing=cur or {}, client_id=dev.client_id)
        act = res.get("control_action")
        plan = res.get("plan") or {}
        if act == "pause":
            with self._lock:
                dev.offset_ms = self._context_offset_ms(dev, payload)
            return _response(directives=[{"type": "AudioPlayer.Stop"}], end_session=True)
        if act == "resume":
            return self._resume_current_at(dev, base_url, self._context_offset_ms(dev, payload))
        if act == "skip":
            return self._handle_next(dev, payload, base_url)
        if act == "star":
            return self._handle_star(dev, payload, base_url)
        if act == "lock_artist":
            return self._handle_lock_artist(dev, res.get("locked_artist"), payload, base_url)
        if act == "unlock_artist":
            return self._handle_unlock_artist(dev, payload, base_url)
        if act == "generate":
            return self._handle_riff(dev, plan, q, payload, base_url)
        if act == "stop_generate":
            return self._handle_stop_ai(dev, payload, base_url)
        if act == "ignore":
            return _response(
                say="Sorry, I didn't catch a music request.",
                reprompt="Say play followed by an artist, song, or mood.",
                end_session=False,
            )

        tracks = res.get("tracks") or []
        if tracks:
            self.generator.stop_radio("switched_to_library", client_id=dev.client_id)
            first = tracks[0]
            say = res.get("summary") or f"Playing {first.get('title')} by {first.get('artist')}."
            return self._play_queue_head(dev, tracks, base_url, say=say)
        return _response(
            say=res.get("summary") or "I couldn't find a match.",
            reprompt="Say play followed by an artist, song, or mood.",
            end_session=False,
        )

    def handle_request(self, payload: dict[str, Any], base_url: str) -> dict[str, Any]:
        dev = self._get_device(payload)
        req = payload.get("request") or {}
        rtype = str(req.get("type") or "")

        if rtype == "LaunchRequest":
            print(f"[alexa] dev={dev.client_id} type=LaunchRequest", flush=True)
            return self._handle_launch(dev, base_url)

        if rtype == "IntentRequest":
            intent = req.get("intent") or {}
            name = str(intent.get("name") or "")
            slots = intent.get("slots") or {}
            slot_vals = {
                k: v.get("value")
                for k, v in slots.items()
                if isinstance(v, dict) and v.get("value")
            }
            print(
                f"[alexa] dev={dev.client_id} type=IntentRequest intent={name} slots={slot_vals}",
                flush=True,
            )

            if name == "CommandIntent":
                q = str(((slots.get("query") or {}).get("value")) or "").strip()
                return self._handle_command_text(dev, q, payload, base_url)
            if name == "MoodIntent":
                mood = str(((slots.get("mood") or {}).get("value")) or "").strip()
                res = self.sonic.play_filter(mood=mood, count=20, client_id=dev.client_id)
                if res.get("tracks"):
                    self.generator.stop_radio("switched_to_library", client_id=dev.client_id)
                    return self._play_queue_head(dev, res["tracks"], base_url, say=res.get("summary") or f"Playing {mood}.")
                return _response(
                    say="I couldn't find tracks for that mood.",
                    reprompt="Say play followed by an artist, song, or mood.",
                    end_session=False,
                )
            if name == "FreeformIntent" or name == "AMAZON.ShuffleOnIntent":
                res = self.sonic.start_freeform(20, client_id=dev.client_id)
                self.generator.stop_radio("switched_to_library", client_id=dev.client_id)
                return self._play_queue_head(dev, res.get("tracks") or [], base_url, say="Freeform drift.")
            if name == "AMAZON.ShuffleOffIntent":
                return self._handle_lock_artist(dev, None, payload, base_url)
            if name == "AMAZON.LoopOnIntent":
                with self._lock:
                    dev.loop_track = True
                    cur = dev.current_track
                return self._resume_current_at(
                    dev,
                    base_url,
                    self._context_offset_ms(dev, payload),
                    say=f"Looping {(cur or {}).get('title') or 'this track'}.",
                )
            if name == "AMAZON.LoopOffIntent":
                with self._lock:
                    dev.loop_track = False
                return self._resume_current_at(
                    dev,
                    base_url,
                    self._context_offset_ms(dev, payload),
                    say="Loop off.",
                )
            if name == "AMAZON.RepeatIntent":
                with self._lock:
                    cur = dev.current_track
                return self._resume_current_at(
                    dev,
                    base_url,
                    0,
                    say=f"Repeating {(cur or {}).get('title') or 'this track'}.",
                )
            if name == "WhatsPlayingIntent":
                with self._lock:
                    cur = dev.current_track
                if not cur:
                    return _response(
                        say="Nothing is playing yet. Tell me an artist, song, or mood.",
                        reprompt="What would you like to hear?",
                        end_session=False,
                    )
                title = cur.get("title") or "Untitled"
                artist = cur.get("artist") or "NeedleDrop"
                msg = f"That's {title} by {artist}."
                if hasattr(self.sonic, "get_session_info"):
                    info = self.sonic.get_session_info(dev.client_id)
                    locked = info.get("locked_artist")
                    active_mood = info.get("active_mood")
                else:
                    locked = getattr(self.sonic, "locked_artist", None)
                    active_mood = getattr(self.sonic, "active_mood", None)
                if locked:
                    msg += f" Locked to {locked}."
                elif active_mood:
                    msg += f" Mood: {active_mood}."
                return _response(say=msg, end_session=True)
            if name == "MoreLikeThisIntent":
                with self._lock:
                    cur = dev.current_track
                if not cur:
                    res = self.sonic.start_freeform(20, client_id=dev.client_id)
                    return self._play_queue_head(dev, res.get("tracks") or [], base_url, say="Freeform drift.")
                if not cur.get("is_generated") and not cur.get("is_favorite") and cur.get("id") is not None:
                    self.sonic.record_feedback(int(cur["id"]), "star", client_id=dev.client_id)
                fresh = [
                    t
                    for t in (self.sonic.next_tracks(15, client_id=dev.client_id) or [])
                    if str(t.get("id")) != str(cur.get("id"))
                ]
                with self._lock:
                    dev.queue = [cur, *fresh]
                    dev.current_idx = 0
                return _response(
                    say=f"Steering closer to {cur.get('title') or 'this track'}.",
                    end_session=True,
                )
            if name == "StopAIIntent":
                return self._handle_stop_ai(dev, payload, base_url)
            if name == "LockArtistIntent":
                artist = str(((slots.get("artist") or {}).get("value")) or "").strip()
                return self._handle_lock_artist(dev, artist or None, payload, base_url)
            if name == "UnlockArtistIntent":
                return self._handle_unlock_artist(dev, payload, base_url)
            if name == "StarIntent":
                return self._handle_star(dev, payload, base_url)
            if name == "RiffIntent":
                with self._lock:
                    cur = dev.current_track
                res = self.sonic.handle_command("riff on this track", now_playing=cur or {}, client_id=dev.client_id)
                return self._handle_riff(dev, res.get("plan"), "riff on this track", payload, base_url)
            if name in {"AMAZON.PauseIntent", "AMAZON.StopIntent", "AMAZON.CancelIntent"}:
                with self._lock:
                    dev.offset_ms = self._context_offset_ms(dev, payload)
                return _response(directives=[{"type": "AudioPlayer.Stop"}], end_session=True)
            if name == "AMAZON.ResumeIntent":
                return self._resume_current_at(dev, base_url, self._context_offset_ms(dev, payload))
            if name == "AMAZON.NextIntent":
                return self._handle_next(dev, payload, base_url)
            if name == "AMAZON.PreviousIntent":
                return self._handle_previous(dev, payload, base_url)
            if name == "AMAZON.StartOverIntent":
                return self._resume_current_at(dev, base_url, 0)
            if name == "AMAZON.HelpIntent":
                return _response(
                    say=(
                        "Say play followed by an artist, song, or mood, like play Jethro Tull, "
                        "or gym mood. You can also say what's playing, more like this, lock this artist, "
                        "star this, freeform, stop AI, or riff on this."
                    ),
                    reprompt="Say play followed by an artist, song, or mood.",
                    end_session=False,
                )
            if name in {"AMAZON.FallbackIntent", "AMAZON.NavigateHomeIntent"}:
                return _response(
                    say="Try saying play followed by an artist or mood, or open NeedleDrop to start listening.",
                    reprompt="Say play followed by an artist, song, or mood.",
                    end_session=False,
                )
            return _response(
                say="I didn't recognize that command.",
                reprompt="Say play followed by an artist, song, or mood.",
                end_session=False,
            )

        if rtype == "AudioPlayer.PlaybackStarted":
            tok = str(req.get("token") or "")
            with self._lock:
                tr = dev.token_map.get(tok)
                if tr:
                    dev.current_track = tr
                    dev.offset_ms = int(req.get("offsetInMilliseconds") or 0)
                    idx = next((i for i, q in enumerate(dev.queue) if q and str(q.get("id")) == str(tr.get("id"))), -1)
                    if idx >= 0:
                        dev.current_idx = idx
                    ahead = dev.queue[dev.current_idx + 1 : dev.current_idx + 3] if dev.current_idx >= 0 else dev.queue[:2]
                else:
                    ahead = []
            if tr:
                if tr.get("is_generated") and tr.get("gen_id"):
                    self.generator.mark_playing(str(tr["gen_id"]))
                elif not tr.get("is_favorite") and tr.get("id") is not None:
                    self.sonic.mark_played(int(tr["id"]), client_id=dev.client_id)
                for nxt in ahead[:2]:
                    r_nxt = self._resolve_track_path(nxt)
                    if r_nxt is not None:
                        try:
                            prefetch_mobile_audio(
                                r_nxt[0], r_nxt[1], r_nxt[2], passthrough_exts=ALEXA_PASSTHROUGH_EXTS
                            )
                        except Exception:  # noqa: BLE001
                            pass
            return {"version": "1.0", "response": {}}

        if rtype == "AudioPlayer.PlaybackNearlyFinished":
            tok = str(req.get("token") or "")
            with self._lock:
                loop_cur = dev.current_track if dev.loop_track else None
            if loop_cur is not None:
                directive = self._make_play_directive(
                    dev,
                    loop_cur,
                    base_url,
                    play_behavior="ENQUEUE",
                    offset_ms=0,
                    expected_prev_token=tok or None,
                )
                return _response(directives=[directive], end_session=True)
            self._insert_pending_ai_up_next(dev)
            with self._lock:
                cur_idx = dev.current_idx
                nxt_idx = cur_idx + 1
                if nxt_idx >= len(dev.queue):
                    fresh = self.sonic.next_tracks(12, client_id=dev.client_id)
                    if fresh:
                        dev.queue.extend(fresh)
                nxt = dev.queue[nxt_idx] if 0 <= nxt_idx < len(dev.queue) else None
                ahead = dev.queue[nxt_idx + 1 : nxt_idx + 3] if nxt else []
            if not nxt:
                return {"version": "1.0", "response": {}}
            self._prewarm_track_and_ahead(nxt, ahead)
            directive = self._make_play_directive(
                dev,
                nxt,
                base_url,
                play_behavior="ENQUEUE",
                offset_ms=0,
                expected_prev_token=tok or None,
            )
            return _response(directives=[directive], end_session=True)

        if rtype == "AudioPlayer.PlaybackStopped":
            with self._lock:
                dev.offset_ms = max(0, int(req.get("offsetInMilliseconds") or 0))
            return {"version": "1.0", "response": {}}

        if rtype == "AudioPlayer.PlaybackFinished":
            tok = str(req.get("token") or "")
            with self._lock:
                tr = dev.token_map.get(tok)
                if tr and dev.current_track and str(tr.get("id")) == str(dev.current_track.get("id")):
                    dev.offset_ms = 0
                elif not tr:
                    dev.offset_ms = 0
            if tr and not tr.get("is_generated") and not tr.get("is_favorite") and tr.get("id") is not None:
                self.sonic.record_feedback(int(tr["id"]), "complete", client_id=dev.client_id)
            return {"version": "1.0", "response": {}}

        if rtype == "AudioPlayer.PlaybackFailed":
            err = req.get("error") or {}
            tok = str(req.get("token") or "")
            with self._lock:
                tr = dev.token_map.get(tok) or dev.current_track
            detail = f"{err.get('type')}: {err.get('message')}"
            print(f"[alexa] PlaybackFailed device={dev.client_id} track={tr.get('id') if tr else None} {detail}", flush=True)
            if self.log_issue_fn:
                self.log_issue_fn(
                    {
                        "event": "alexa_playback_failed",
                        "client_id": dev.client_id,
                        "track_id": tr.get("id") if tr else None,
                        "artist": tr.get("artist") if tr else None,
                        "title": tr.get("title") if tr else None,
                        "ext": tr.get("ext") if tr else None,
                        "quality": "mobile",
                        "detail": detail,
                    }
                )
            return {"version": "1.0", "response": {}}

        if rtype in {"SessionEndedRequest", "System.ExceptionEncountered"}:
            return {"version": "1.0", "response": {}}

        return {"version": "1.0", "response": {}}
