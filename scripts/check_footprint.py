"""Automated 24/7 resource-footprint check for NeedleDrop."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from typing import Any

import psutil


def _fetch_status(url: str, timeout: float = 3.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _electron_totals() -> tuple[int, float, float, float]:
    count = 0
    rss_mb = 0.0
    commit_mb = 0.0
    cpu_s = 0.0
    for proc in psutil.process_iter(["name", "memory_info", "cpu_times"]):
        try:
            if (proc.info["name"] or "").lower() != "electron.exe":
                continue
            mi = proc.info["memory_info"]
            ct = proc.info["cpu_times"]
            count += 1
            if mi is not None:
                rss_mb += mi.rss / (1024 * 1024)
                commit_mb += getattr(mi, "private", mi.vms) / (1024 * 1024)
            if ct is not None:
                cpu_s += (ct.user or 0.0) + (ct.system or 0.0)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return count, rss_mb, commit_mb, cpu_s


def main() -> int:
    parser = argparse.ArgumentParser(description="Check NeedleDrop memory/CPU footprint budgets.")
    parser.add_argument("--url", default="http://127.0.0.1:8787/api/status", help="Backend status URL.")
    parser.add_argument("--max-backend-commit-mb", type=float, default=1100.0)
    parser.add_argument("--max-electron-commit-mb", type=float, default=400.0)
    parser.add_argument("--require-acestep-asleep", action="store_true")
    args = parser.parse_args()

    failures: list[str] = []
    try:
        st = _fetch_status(args.url)
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: could not reach {args.url}: {type(exc).__name__}: {exc}")
        return 1

    mem = st.get("memory") or {}
    be_rss = float(mem.get("rss_mb") or 0.0)
    be_commit = float(mem.get("commit_mb") or 0.0)
    gen = st.get("generator") or {}
    ml = st.get("ml_worker") or {}
    el_count, el_rss, el_commit, el_cpu = _electron_totals()

    print(f"Backend (:8787): RSS={be_rss:.1f} MB | Commit={be_commit:.1f} MB (budget <= {args.max_backend_commit_mb:.0f} MB)")
    print(f"Electron ({el_count} procs): RSS={el_rss:.1f} MB | Commit={el_commit:.1f} MB (budget <= {args.max_electron_commit_mb:.0f} MB) | CPU={el_cpu:.1f}s")
    print(
        f"ACE-Step (:8001): available={gen.get('available')} running={gen.get('running')} "
        f"can_autostart={gen.get('can_autostart')} last_error={gen.get('last_error')!r}"
    )
    print(
        f"ML Worker: running={ml.get('running')} whisper_loaded={ml.get('whisper_loaded')} "
        f"clap_loaded={ml.get('clap_loaded')} idle_sec={ml.get('idle_sec')}"
    )

    if be_commit > args.max_backend_commit_mb:
        failures.append(f"Backend commit {be_commit:.1f} MB exceeds {args.max_backend_commit_mb:.0f} MB")
    if el_commit > args.max_electron_commit_mb:
        failures.append(f"Electron commit {el_commit:.1f} MB exceeds {args.max_electron_commit_mb:.0f} MB")
    if args.require_acestep_asleep and gen.get("running"):
        failures.append("ACE-Step (:8001) is running when --require-acestep-asleep was specified")
    if gen.get("can_autostart") and not gen.get("running") and gen.get("last_error"):
        failures.append(f"Sleeping ACE-Step reported stale last_error: {gen.get('last_error')!r}")

    if failures:
        print("\nFAILURES:")
        for msg in failures:
            print(f"  - {msg}")
        return 1

    print("\nPASS: All footprint budgets within limits.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
