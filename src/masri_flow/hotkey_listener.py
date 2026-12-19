"""Global hotkey listener (Windows low-level keyboard / mouse hooks via pynput).

The hook callbacks only classify the event, optionally suppress it, and queue it; everything else
runs on a dispatcher thread (Windows drops hooks whose callbacks are slow).

Gestures (:class:`Gesture`) turn raw key events into actions: ``start`` / ``stop`` (hold mode),
``toggle`` (toggle mode) and ``cancel`` (a modifier hotkey turned out to be part of a shortcut).
"""

from __future__ import annotations

import ctypes
import logging
import queue
import sys
import threading
import time
from typing import Callable

from pynput import keyboard, mouse

from masri_flow import hotkeys
from masri_flow.hotkeys import HotkeySpec

logger = logging.getLogger(__name__)

HOLD_DELAY_SEC = 0.30    # modifiers must be held this long before recording starts
TAP_MAX_SEC = 1.0        # toggle mode: a modifier tap longer than this is not a toggle

WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP = 0x100, 0x101, 0x104, 0x105
WM_LBUTTONDOWN, WM_RBUTTONDOWN, WM_MBUTTONDOWN = 0x201, 0x204, 0x207
WM_XBUTTONDOWN, WM_XBUTTONUP = 0x20B, 0x20C
LLKHF_INJECTED = 0x10
LLMHF_INJECTED = 0x01
VK_ESCAPE = 0x1B
VK_MENU_MASK = 0xE8  # unassigned key; tapping it stops Alt from opening an app's menu bar

Action = str  # "start" | "stop" | "toggle" | "cancel"


class Gesture:
    """Pure state machine (no threads, no clock) so it can be tested directly."""

    def __init__(self, spec: HotkeySpec, mode: str) -> None:
        self.spec = spec
        self.mode = mode
        self.down = False
        self.down_at = 0.0
        self.chord = False
        self.active = False  # recording was started by this hold

    def key_down(self, now: float) -> list[Action]:
        if self.down:
            return []  # auto-repeat
        self.down, self.down_at, self.chord = True, now, False
        if not self.spec.is_modifier:
            if self.mode == "hold":
                self.active = True
                return ["start"]
            return ["toggle"]
        return []  # modifiers: wait for tick() (hold) or key_up() (toggle)

    def key_up(self, now: float) -> list[Action]:
        if not self.down:
            return []
        self.down = False
        if self.mode == "hold":
            if self.active:
                self.active = False
                return ["stop"]
            return []
        if self.spec.is_modifier and not self.chord and now - self.down_at <= TAP_MAX_SEC:
            return ["toggle"]
        return []

    def other_input(self, now: float) -> list[Action]:
        """Another key / mouse button while a modifier hotkey is held: it's a shortcut."""
        if not (self.down and self.spec.is_modifier):
            return []
        self.chord = True
        if self.active:
            self.active = False
            return ["cancel"]
        return []

    def tick(self, now: float) -> list[Action]:
        if self.pending_deadline() is not None and now >= self.down_at + HOLD_DELAY_SEC:
            self.active = True
            return ["start"]
        return []

    def pending_deadline(self) -> float | None:
        if self.mode == "hold" and self.spec.is_modifier and self.down and not self.chord and not self.active:
            return self.down_at + HOLD_DELAY_SEC
        return None


def _mouse_button_held() -> bool:
    """True while a mouse button is down (Ctrl+click / Ctrl+drag must not start dictation)."""
    if sys.platform != "win32":
        return False
    state = ctypes.windll.user32.GetAsyncKeyState
    return any(state(vk) & 0x8000 for vk in (0x01, 0x02, 0x04))


def _tap_menu_mask() -> None:
    if sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    user32.keybd_event(VK_MENU_MASK, 0, 0, 0)
    user32.keybd_event(VK_MENU_MASK, 0, 2, 0)  # KEYEVENTF_KEYUP


class HotkeyListener:
    def __init__(self, on_action: Callable[[Action], None]) -> None:
        self._on_action = on_action
        self._lock = threading.Lock()
        self._spec = hotkeys.resolve(hotkeys.DEFAULT_HOTKEY)
        self._gesture = Gesture(self._spec, "hold")
        self._capture: Callable[[str | None, str], None] | None = None
        self._events: queue.Queue[tuple] = queue.Queue()
        self._kb: keyboard.Listener | None = None
        self._mouse: mouse.Listener | None = None
        self._thread: threading.Thread | None = None
        self._running = False

    # ------------------------------------------------------------------ public

    def configure(self, hotkey_id: str, mode: str) -> None:
        spec = hotkeys.resolve(hotkey_id)
        with self._lock:
            self._spec = spec
            self._gesture = Gesture(spec, mode)
        self._update_mouse_hook()
        logger.info("Hotkey: %s (%s mode)", spec.label, mode)

    def capture(self, callback: Callable[[str | None, str], None]) -> None:
        """Report the next key / side button as ``callback(hotkey_id, label)``; Esc gives (None, "")."""
        with self._lock:
            self._capture = callback
        self._update_mouse_hook()

    def cancel_capture(self) -> None:
        with self._lock:
            self._capture = None
        self._update_mouse_hook()

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._dispatch, name="hotkey-dispatch", daemon=True)
        self._thread.start()
        self._kb = keyboard.Listener(win32_event_filter=self._keyboard_filter)
        self._kb.start()
        self._update_mouse_hook()

    def stop(self) -> None:
        self._running = False
        self._events.put(("quit",))
        for listener in (self._kb, self._mouse):
            if listener is not None:
                listener.stop()

    # ------------------------------------------------------------- hook side

    def _update_mouse_hook(self) -> None:
        """The mouse hook is only installed when needed (it sees every mouse move)."""
        if not self._running:
            return
        with self._lock:
            needed = self._spec.mouse_button is not None or self._capture is not None
        if needed and self._mouse is None:
            self._mouse = mouse.Listener(win32_event_filter=self._mouse_filter)
            self._mouse.start()
        elif not needed and self._mouse is not None:
            self._mouse.stop()
            self._mouse = None

    def _keyboard_filter(self, msg: int, data) -> bool:
        if data.flags & LLKHF_INJECTED:
            return False  # our own Ctrl+V paste, the Alt menu mask, other automation
        vk = data.vkCode
        if vk == hotkeys.VK_LCONTROL and data.scanCode & 0x200:
            return False  # fake Left Ctrl that AltGr layouts send with Right Alt
        down = msg in (WM_KEYDOWN, WM_SYSKEYDOWN)
        up = msg in (WM_KEYUP, WM_SYSKEYUP)
        with self._lock:
            capturing = self._capture is not None
            spec = self._spec
        if capturing:
            if down:
                self._events.put(("captured_key", vk))
            if self._kb is not None:
                self._kb.suppress_event()  # nothing reaches apps while picking a key
            return False
        if vk == spec.vk:
            if down or up:
                self._events.put(("down" if down else "up", time.monotonic()))
            if spec.suppress and self._kb is not None:
                self._kb.suppress_event()
        elif down:
            self._events.put(("other", time.monotonic()))
        return False

    def _mouse_filter(self, msg: int, data) -> bool:
        if data.flags & LLMHF_INJECTED:
            return False
        hook = self._mouse
        with self._lock:
            capturing = self._capture is not None
            spec = self._spec
        if msg in (WM_XBUTTONDOWN, WM_XBUTTONUP):
            button = data.mouseData >> 16
            if capturing:
                if msg == WM_XBUTTONDOWN:
                    self._events.put(("captured_mouse", button))
                if hook is not None:
                    hook.suppress_event()
            elif button == spec.mouse_button:
                self._events.put(("down" if msg == WM_XBUTTONDOWN else "up", time.monotonic()))
                if hook is not None:
                    hook.suppress_event()
        elif msg in (WM_LBUTTONDOWN, WM_RBUTTONDOWN, WM_MBUTTONDOWN) and not capturing:
            self._events.put(("other", time.monotonic()))
        return False

    # -------------------------------------------------------- dispatcher side

    def _dispatch(self) -> None:
        while self._running:
            with self._lock:
                gesture = self._gesture
            deadline = gesture.pending_deadline()
            timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                event = self._events.get(timeout=timeout)
            except queue.Empty:
                event = ("tick", time.monotonic())
            try:
                self._handle(event)
            except Exception:
                logger.exception("Hotkey handling failed")

    def _handle(self, event: tuple) -> None:
        kind = event[0]
        if kind == "quit":
            return
        if kind in ("captured_key", "captured_mouse"):
            self._finish_capture(kind, event[1])
            return
        with self._lock:
            gesture = self._gesture
        now = event[1]
        if kind == "down":
            if gesture.spec.is_alt:
                _tap_menu_mask()  # holding Alt alone must not open the app's menu bar on release
            actions = gesture.key_down(now)
        elif kind == "up":
            actions = gesture.key_up(now)
        elif kind == "other":
            actions = gesture.other_input(now)
        else:  # tick
            if _mouse_button_held():
                actions = gesture.other_input(now)
            else:
                actions = gesture.tick(now)
        for action in actions:
            self._on_action(action)

    def _finish_capture(self, kind: str, value: int) -> None:
        with self._lock:
            callback, self._capture = self._capture, None
        self._update_mouse_hook()
        if callback is None:
            return
        if kind == "captured_mouse":
            hotkey_id = hotkeys.mouse_id(value)
        elif value == VK_ESCAPE:
            callback(None, "")
            return
        elif hotkeys.is_typing_key(value):
            callback(None, "That key is needed for typing — pick another one")
            return
        else:
            hotkey_id = hotkeys.vk_id(value)
        callback(hotkey_id, hotkeys.hotkey_label(hotkey_id))
