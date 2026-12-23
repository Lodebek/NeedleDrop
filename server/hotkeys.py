"""Windows low-level keyboard hook (WH_KEYBOARD_LL) for press-any-key global & media-key binding."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

IS_WINDOWS = sys.platform == "win32"

VALID_ACTIONS = ("command", "nope", "play_pause", "toggle_duck")

MODIFIER_VKS = {
    0x10, 0x11, 0x12,  # Shift, Ctrl, Alt
    0xA0, 0xA1,        # LShift, RShift
    0xA2, 0xA3,        # LCtrl, RCtrl
    0xA4, 0xA5,        # LAlt, RAlt
    0x5B, 0x5C,        # LWin, RWin
}

# Media & launch keys that should be swallowed when bound so Windows doesn't also launch Media Player
SWALLOW_VKS = {
    0xB0,  # VK_MEDIA_NEXT_TRACK
    0xB1,  # VK_MEDIA_PREV_TRACK
    0xB2,  # VK_MEDIA_STOP
    0xB3,  # VK_MEDIA_PLAY_PAUSE
    0xB5,  # VK_LAUNCH_MEDIA_SELECT (Logitech Music button)
    0xB6,  # VK_LAUNCH_APP1
    0xB7,  # VK_LAUNCH_APP2
}

VK_NAMES: dict[int, str] = {
    0x08: "Backspace",
    0x09: "Tab",
    0x0D: "Enter",
    0x13: "Pause/Break",
    0x14: "CapsLock",
    0x1B: "Esc",
    0x20: "Space",
    0x21: "PageUp",
    0x22: "PageDown",
    0x23: "End",
    0x24: "Home",
    0x25: "Left",
    0x26: "Up",
    0x27: "Right",
    0x28: "Down",
    0x2C: "PrintScreen",
    0x2D: "Insert",
    0x2E: "Delete",
    0x6A: "Numpad *",
    0x6B: "Numpad +",
    0x6D: "Numpad -",
    0x6E: "Numpad .",
    0x6F: "Numpad /",
    0x90: "NumLock",
    0x91: "ScrollLock",
    0xAD: "Volume Mute",
    0xAE: "Volume Down",
    0xAF: "Volume Up",
    0xB0: "Media Next",
    0xB1: "Media Prev",
    0xB2: "Media Stop",
    0xB3: "Media Play/Pause",
    0xB4: "Launch Mail",
    0xB5: "Media Select (Music)",
    0xB6: "Launch App 1",
    0xB7: "Launch App 2",
    0xA6: "Browser Back",
    0xA7: "Browser Forward",
    0xA8: "Browser Refresh",
    0xA9: "Browser Stop",
    0xAA: "Browser Search",
    0xAB: "Browser Favorites",
    0xAC: "Browser Home",
    0xBA: ";",
    0xBB: "=",
    0xBC: ",",
    0xBD: "-",
    0xBE: ".",
    0xBF: "/",
    0xC0: "`",
    0xDB: "[",
    0xDC: "\\",
    0xDD: "]",
    0xDE: "'",
}

for _i in range(26):
    VK_NAMES[0x41 + _i] = chr(0x41 + _i)
for _i in range(10):
    VK_NAMES[0x30 + _i] = str(_i)
    VK_NAMES[0x60 + _i] = f"Numpad {_i}"
for _i in range(24):
    VK_NAMES[0x70 + _i] = f"F{_i + 1}"


def format_binding(binding: dict[str, Any] | None) -> str:
    if not binding:
        return "Unassigned"
    vk = int(binding.get("vk", 0))
    parts: list[str] = []
    if binding.get("ctrl"):
        parts.append("Ctrl")
    if binding.get("alt"):
        parts.append("Alt")
    if binding.get("shift"):
        parts.append("Shift")
    parts.append(VK_NAMES.get(vk, f"VK_0x{vk:02X}"))
    return "+".join(parts)


DEFAULT_BINDINGS: dict[str, dict[str, Any] | None] = {
    "command": {"vk": 0x44, "ctrl": True, "alt": True, "shift": False, "label": "Ctrl+Alt+D"},
    "nope": {"vk": 0x4E, "ctrl": True, "alt": True, "shift": False, "label": "Ctrl+Alt+N"},
    "play_pause": {"vk": 0x50, "ctrl": True, "alt": True, "shift": False, "label": "Ctrl+Alt+P"},
    "toggle_duck": None,
}

if IS_WINDOWS:
    WH_KEYBOARD_LL = 13
    WM_KEYDOWN = 0x0100
    WM_SYSKEYDOWN = 0x0104
    WM_QUIT = 0x0012
    PM_NOREMOVE = 0x0000

    LRESULT = ctypes.c_ssize_t
    HHOOK = ctypes.c_void_p
    WPARAM = ctypes.c_size_t
    LPARAM = ctypes.c_ssize_t

    class KBDLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("vkCode", wintypes.DWORD),
            ("scanCode", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, WPARAM, LPARAM)

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
    user32.SetWindowsHookExW.restype = HHOOK
    user32.CallNextHookEx.argtypes = [HHOOK, ctypes.c_int, WPARAM, LPARAM]
    user32.CallNextHookEx.restype = LRESULT
    user32.UnhookWindowsHookEx.argtypes = [HHOOK]
    user32.UnhookWindowsHookEx.restype = wintypes.BOOL
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short
    user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    user32.GetMessageW.restype = wintypes.BOOL
    user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
    user32.PeekMessageW.restype = wintypes.BOOL
    user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, WPARAM, LPARAM]
    user32.PostThreadMessageW.restype = wintypes.BOOL
    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD


class WindowsHotkeyManager:
    """Global low-level keyboard hook supporting any VK code including Logitech media keys."""

    def __init__(
        self,
        config_path: str = "data/hotkeys.json",
        on_action: Callable[[str], None] | None = None,
        on_capture: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.on_action = on_action
        self.on_capture = on_capture

        self._lock = threading.Lock()
        self.bindings: dict[str, dict[str, Any] | None] = self._load_bindings()
        self.capturing_action: str | None = None
        self.hook_active: bool = False
        self._last_error: str | None = None

        self._hook_thread: threading.Thread | None = None
        self._hook_thread_id: int | None = None
        self._hook_handle: Any = None
        self._hook_proc_ref: Any = None  # keep GC reference alive!
        self._ready_event = threading.Event()

        self._dispatch_queue: queue.Queue[tuple[str, Any] | None] = queue.Queue()
        self._dispatch_thread: threading.Thread | None = None
        self._last_fire: dict[str, float] = {}

    def _load_bindings(self) -> dict[str, dict[str, Any] | None]:
        out: dict[str, dict[str, Any] | None] = {k: (dict(v) if v else None) for k, v in DEFAULT_BINDINGS.items()}
        if not self.config_path.exists():
            return out
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for action in VALID_ACTIONS:
                    if action in raw:
                        val = raw[action]
                        if val is None:
                            out[action] = None
                        elif isinstance(val, dict) and "vk" in val:
                            b = {
                                "vk": int(val["vk"]),
                                "ctrl": bool(val.get("ctrl", False)),
                                "alt": bool(val.get("alt", False)),
                                "shift": bool(val.get("shift", False)),
                            }
                            b["label"] = format_binding(b)
                            out[action] = b
        except Exception:  # noqa: BLE001
            pass
        return out

    def _save_bindings_unlocked(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.bindings, indent=2), encoding="utf-8")
        os.replace(tmp, self.config_path)

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "available": IS_WINDOWS,
                "hook_active": self.hook_active,
                "capturing": self.capturing_action,
                "bindings": {k: (dict(v) if v else None) for k, v in self.bindings.items()},
                "last_error": self._last_error,
            }

    def start_capture(self, action: str) -> dict[str, Any]:
        if action not in VALID_ACTIONS:
            raise ValueError(f"Unknown action: {action}")
        with self._lock:
            self.capturing_action = action
        self._dispatch_queue.put(("capture", {"status": "waiting", "action": action}))
        return self.get_state()

    def cancel_capture(self) -> dict[str, Any]:
        prev = None
        with self._lock:
            prev = self.capturing_action
            self.capturing_action = None
        if prev:
            self._dispatch_queue.put(("capture", {"status": "cancelled", "action": prev}))
        return self.get_state()

    def clear_binding(self, action: str) -> dict[str, Any]:
        if action not in VALID_ACTIONS:
            raise ValueError(f"Unknown action: {action}")
        with self._lock:
            self.bindings[action] = None
            if self.capturing_action == action:
                self.capturing_action = None
            self._save_bindings_unlocked()
        return self.get_state()

    def start(self) -> None:
        if not IS_WINDOWS or self._hook_thread is not None:
            return
        self._ready_event.clear()
        self._dispatch_thread = threading.Thread(target=self._dispatch_loop, name="hotkey-dispatch", daemon=True)
        self._dispatch_thread.start()
        self._hook_thread = threading.Thread(target=self._hook_loop, name="hotkey-ll", daemon=True)
        self._hook_thread.start()
        self._ready_event.wait(timeout=2.0)

    def stop(self) -> None:
        if not IS_WINDOWS:
            return
        tid = self._hook_thread_id
        if tid is not None:
            try:
                user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            except Exception:  # noqa: BLE001
                pass
        if self._hook_thread is not None:
            self._hook_thread.join(timeout=2.0)
            self._hook_thread = None
        self._dispatch_queue.put(None)
        if self._dispatch_thread is not None:
            self._dispatch_thread.join(timeout=2.0)
            self._dispatch_thread = None

    def _dispatch_loop(self) -> None:
        while True:
            item = self._dispatch_queue.get()
            if item is None:
                break
            kind, payload = item
            try:
                if kind == "action" and self.on_action:
                    self.on_action(str(payload))
                elif kind == "capture" and self.on_capture:
                    self.on_capture(dict(payload))
            except Exception:  # noqa: BLE001
                pass

    def _hook_loop(self) -> None:
        msg = wintypes.MSG()
        # Ensure message queue exists for this thread before PostThreadMessageW
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_NOREMOVE)
        self._hook_thread_id = int(kernel32.GetCurrentThreadId())

        def _proc(nCode: int, wParam: int, lParam: int) -> int:
            swallow = False
            if nCode >= 0 and wParam in (WM_KEYDOWN, WM_SYSKEYDOWN):
                try:
                    kb = ctypes.cast(lParam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                    vk = int(kb.vkCode)
                    if vk not in MODIFIER_VKS:
                        ctrl = bool(user32.GetAsyncKeyState(0x11) & 0x8000)
                        alt = bool(user32.GetAsyncKeyState(0x12) & 0x8000)
                        shift = bool(user32.GetAsyncKeyState(0x10) & 0x8000)

                        # Keep check super fast inside hook callback
                        with self._lock:
                            cap_action = self.capturing_action
                            if cap_action is not None:
                                self.capturing_action = None
                                if vk == 0x1B and not ctrl and not alt and not shift:
                                    self._dispatch_queue.put(("capture", {"status": "cancelled", "action": cap_action}))
                                else:
                                    binding = {"vk": vk, "ctrl": ctrl, "alt": alt, "shift": shift}
                                    binding["label"] = format_binding(binding)
                                    # Clear any duplicate slot using same chord
                                    for other, existing in self.bindings.items():
                                        if other != cap_action and existing:
                                            if (
                                                existing.get("vk") == vk
                                                and bool(existing.get("ctrl")) == ctrl
                                                and bool(existing.get("alt")) == alt
                                                and bool(existing.get("shift")) == shift
                                            ):
                                                self.bindings[other] = None
                                    self.bindings[cap_action] = binding
                                    self._save_bindings_unlocked()
                                    self._dispatch_queue.put(
                                        (
                                            "capture",
                                            {
                                                "status": "bound",
                                                "action": cap_action,
                                                "binding": dict(binding),
                                                "bindings": {k: (dict(v) if v else None) for k, v in self.bindings.items()},
                                            },
                                        )
                                    )
                                swallow = True
                            else:
                                for action, b in self.bindings.items():
                                    if not b:
                                        continue
                                    if (
                                        b.get("vk") == vk
                                        and bool(b.get("ctrl")) == ctrl
                                        and bool(b.get("alt")) == alt
                                        and bool(b.get("shift")) == shift
                                    ):
                                        now = time.monotonic()
                                        if (now - self._last_fire.get(action, 0.0)) > 0.22:
                                            self._last_fire[action] = now
                                            self._dispatch_queue.put(("action", action))
                                        if vk in SWALLOW_VKS:
                                            swallow = True
                                        break
                except Exception:  # noqa: BLE001
                    pass

            if swallow:
                return 1
            return int(user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam))

        self._hook_proc_ref = HOOKPROC(_proc)
        # WH_KEYBOARD_LL accepts hMod=None in modern Windows Python processes
        handle = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._hook_proc_ref, None, 0)
        if not handle:
            err = ctypes.get_last_error()
            with self._lock:
                self.hook_active = False
                self._last_error = f"SetWindowsHookExW failed (winerr={err})"
            self._ready_event.set()
            return

        self._hook_handle = handle
        with self._lock:
            self.hook_active = True
            self._last_error = None
        self._ready_event.set()

        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                pass
        finally:
            try:
                user32.UnhookWindowsHookEx(self._hook_handle)
            except Exception:  # noqa: BLE001
                pass
            self._hook_handle = None
            with self._lock:
                self.hook_active = False
