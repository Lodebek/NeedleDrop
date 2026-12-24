"""Defense-in-depth auth for NeedleDrop (Tailscale Serve & Cloudflare Tunnel ready).

- Direct loopback requests (127.0.0.1 / ::1 with NO reverse-proxy headers) bypass auth so the
  local Electron deck works with zero friction.
- Any proxied or non-loopback request must pass:
  1. Identity header allowlist (when NEEDLEDROP_ALLOWED_USERS is set):
     Tailscale-User-Login or Cf-Access-Authenticated-User-Email must match an allowed email.
  2. App secret: valid HMAC-SHA256 signed `nd_session` cookie (30-day TTL) or
     `Authorization: Bearer <token>` matching the persistent token in `data/auth.json`
     (overridable via NEEDLEDROP_AUTH_TOKEN).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Mapping

SESSION_COOKIE_NAME = "nd_session"
PROXY_HEADERS = (
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "tailscale-user-login",
    "cf-access-authenticated-user-email",
    "cf-connecting-ip",
)


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal stdlib .env loader (does not override already-set environment variables)."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception as exc:  # noqa: BLE001
        print(f"[auth] Warning: failed to load {env_path}: {exc}", flush=True)


def _header_get(headers: Mapping[str, str], name: str) -> str:
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return str(v or "").strip()
    return ""


class AuthManager:
    def __init__(self, auth_path: str | Path = "data/auth.json", env_path: str | Path = ".env") -> None:
        load_dotenv(env_path)
        self.auth_path = Path(auth_path)
        self._lock = threading.Lock()
        self._login_failures: dict[str, deque[float]] = {}
        self._gen_events: dict[str, deque[float]] = {}
        self._pair_codes: dict[str, float] = {}

        data = self._load_or_create()
        env_token = os.environ.get("NEEDLEDROP_AUTH_TOKEN", "").strip()
        self.token: str = env_token or str(data["token"])
        self.signing_key: bytes = str(data["signing_key"]).encode("utf-8")
        self.remote_url: str = os.environ.get("NEEDLEDROP_REMOTE_URL", "").strip().rstrip("/")

        raw_users = os.environ.get("NEEDLEDROP_ALLOWED_USERS", "")
        self.allowed_users: set[str] = {
            u.strip().lower() for u in raw_users.split(",") if u.strip()
        }

    def _load_or_create(self) -> dict[str, str]:
        if self.auth_path.is_file():
            try:
                loaded = json.loads(self.auth_path.read_text(encoding="utf-8"))
                if loaded.get("token") and loaded.get("signing_key"):
                    return {"token": str(loaded["token"]), "signing_key": str(loaded["signing_key"])}
            except Exception:  # noqa: BLE001
                pass
        creds = {
            "token": secrets.token_urlsafe(32),
            "signing_key": secrets.token_urlsafe(32),
        }
        self.auth_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.auth_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(creds, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.auth_path)
        print(f"[auth] Generated persistent remote auth credentials at {self.auth_path}", flush=True)
        return creds

    def is_proxied(self, headers: Mapping[str, str], client_host: str | None) -> bool:
        host = (client_host or "").strip()
        if host not in {"127.0.0.1", "::1"}:
            return True
        lower_keys = {k.lower() for k in headers.keys()}
        return any(h in lower_keys for h in PROXY_HEADERS)

    def is_https(self, headers: Mapping[str, str], scheme: str) -> bool:
        proto = _header_get(headers, "x-forwarded-proto").split(",", 1)[0].strip().lower()
        return proto == "https" or (scheme or "").lower() == "https"

    def identity_from_headers(self, headers: Mapping[str, str]) -> str:
        ts_user = _header_get(headers, "tailscale-user-login").lower()
        if ts_user:
            return ts_user
        cf_user = _header_get(headers, "cf-access-authenticated-user-email").lower()
        if cf_user:
            return cf_user
        return ""

    def client_key(self, headers: Mapping[str, str], client_host: str | None) -> str:
        cf_ip = _header_get(headers, "cf-connecting-ip")
        if cf_ip:
            return cf_ip
        xff = _header_get(headers, "x-forwarded-for").split(",", 1)[0].strip()
        if xff:
            return xff
        return (client_host or "unknown").strip()

    def _prune_window(self, dq: deque[float], window_sec: float, now: float) -> None:
        cutoff = now - window_sec
        while dq and dq[0] < cutoff:
            dq.popleft()

    def is_login_rate_limited(self, key: str, max_failures: int = 6, window_sec: float = 60.0) -> bool:
        now = time.monotonic()
        with self._lock:
            dq = self._login_failures.get(key)
            if not dq:
                return False
            self._prune_window(dq, window_sec, now)
            return len(dq) >= max_failures

    def record_login_failure(self, key: str, window_sec: float = 60.0) -> None:
        now = time.monotonic()
        with self._lock:
            dq = self._login_failures.setdefault(key, deque())
            self._prune_window(dq, window_sec, now)
            dq.append(now)

    def clear_login_failures(self, key: str) -> None:
        with self._lock:
            self._login_failures.pop(key, None)

    def create_pair_code(self, ttl_sec: int = 300) -> tuple[str, int]:
        """Generate a single-use short-lived pairing code for QR onboarding."""
        now = time.time()
        with self._lock:
            expired = [c for c, exp in self._pair_codes.items() if exp < now]
            for c in expired:
                self._pair_codes.pop(c, None)
            while len(self._pair_codes) >= 10:
                oldest = min(self._pair_codes, key=self._pair_codes.get)
                self._pair_codes.pop(oldest, None)
            code = secrets.token_urlsafe(16)
            self._pair_codes[code] = now + int(ttl_sec)
        return code, int(ttl_sec)

    def consume_pair_code(self, candidate: str | None) -> bool:
        """Atomically verify and consume a single-use pairing code."""
        if not candidate:
            return False
        cand_b = candidate.strip().encode("utf-8")
        now = time.time()
        matched_key: str | None = None
        matched_exp: float = 0.0
        with self._lock:
            for code, exp in list(self._pair_codes.items()):
                if hmac.compare_digest(code.encode("utf-8"), cand_b):
                    matched_key = code
                    matched_exp = exp
            if matched_key is not None:
                self._pair_codes.pop(matched_key, None)
            # Clean any expired entries opportunistically
            for code, exp in list(self._pair_codes.items()):
                if exp < now:
                    self._pair_codes.pop(code, None)
        return matched_key is not None and now <= matched_exp

    def allow_generate(self, key: str, max_calls: int = 6, window_sec: float = 60.0) -> bool:
        now = time.monotonic()
        with self._lock:
            dq = self._gen_events.setdefault(key, deque())
            self._prune_window(dq, window_sec, now)
            if len(dq) >= max_calls:
                return False
            dq.append(now)
            return True

    def verify_token(self, candidate: str | None) -> bool:
        if not candidate:
            return False
        return hmac.compare_digest(candidate.strip().encode("utf-8"), self.token.encode("utf-8"))

    def make_session_cookie(self, ttl_sec: int = 30 * 86400) -> str:
        exp = int(time.time()) + int(ttl_sec)
        nonce = secrets.token_urlsafe(12)
        payload = f"{exp}.{nonce}".encode("utf-8")
        sig = hmac.new(self.signing_key, payload, hashlib.sha256).digest()
        sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
        return f"{exp}.{nonce}.{sig_b64}"

    def verify_session_cookie(self, cookie_val: str | None) -> bool:
        if not cookie_val:
            return False
        parts = cookie_val.split(".")
        if len(parts) != 3:
            return False
        exp_s, nonce, sig_b64 = parts
        try:
            exp = int(exp_s)
        except ValueError:
            return False
        if exp < int(time.time()):
            return False
        payload = f"{exp_s}.{nonce}".encode("utf-8")
        expected = hmac.new(self.signing_key, payload, hashlib.sha256).digest()
        expected_b64 = base64.urlsafe_b64encode(expected).decode("ascii").rstrip("=")
        return hmac.compare_digest(sig_b64.encode("ascii"), expected_b64.encode("ascii"))

    def check_identity(self, headers: Mapping[str, str]) -> tuple[bool, str]:
        if not self.allowed_users:
            return True, ""
        ident = self.identity_from_headers(headers)
        if not ident or ident not in self.allowed_users:
            return False, f"Identity {ident or '(missing)'} not in allowlist"
        return True, ""

    def check_request_auth(
        self,
        headers: Mapping[str, str],
        cookies: Mapping[str, str],
        client_host: str | None,
    ) -> tuple[bool, int, str]:
        if not self.is_proxied(headers, client_host):
            return True, 200, ""

        ok_id, reason = self.check_identity(headers)
        if not ok_id:
            print(f"[auth] 403 {self.client_key(headers, client_host)}: {reason}", flush=True)
            return False, 403, reason

        auth_hdr = _header_get(headers, "authorization")
        if auth_hdr.lower().startswith("bearer "):
            bearer = auth_hdr[7:].strip()
            if self.verify_token(bearer):
                return True, 200, ""

        if self.verify_session_cookie(cookies.get(SESSION_COOKIE_NAME)):
            return True, 200, ""

        print(f"[auth] 401 {self.client_key(headers, client_host)}: missing/invalid token or session", flush=True)
        return False, 401, "Authentication required"
