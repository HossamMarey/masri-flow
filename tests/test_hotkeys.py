"""Hotkey catalogue, the gesture state machine, and the hook filters (fed fake hook data)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from masri_flow import hotkeys
from masri_flow.hotkey_listener import (
    HOLD_DELAY_SEC,
    LLKHF_INJECTED,
    WM_KEYDOWN,
    WM_KEYUP,
    WM_XBUTTONDOWN,
    Gesture,
    HotkeyListener,
)


def test_catalogue_has_left_and_right_modifiers_and_more() -> None:
    for hotkey_id in ("ctrl_l", "ctrl_r", "alt_l", "alt_r", "shift_l", "shift_r", "caps_lock",
                      "scroll_lock", "num_lock", "pause", "insert", "menu", "f1", "f12", "mouse_x1", "mouse_x2"):
        assert hotkey_id in hotkeys.HOTKEYS
    assert hotkeys.DEFAULT_HOTKEY == "ctrl_l"
    assert hotkeys.resolve("ctrl_l").vk == 0xA2 and hotkeys.resolve("ctrl_r").vk == 0xA3
    assert hotkeys.resolve("f9").vk == 0x78


def test_resolve_aliases_custom_and_unknown() -> None:
    assert hotkeys.resolve("ctrl").id == "ctrl_l"                 # old pynput name
    custom = hotkeys.resolve("vk_0x7C")                           # F13 from a macro keyboard
    assert custom.vk == 0x7C and custom.label
    assert hotkeys.resolve("no-such-key").id == "ctrl_l"
    assert hotkeys.vk_id(0x14) == "caps_lock" and hotkeys.vk_id(0x7C) == "vk_0x7C"


def test_which_keys_are_suppressed() -> None:
    assert not hotkeys.resolve("ctrl_l").suppress                 # Ctrl+C must keep working
    assert hotkeys.resolve("caps_lock").suppress                  # no CAPS toggling
    assert hotkeys.resolve("mouse_x1").suppress                   # no browser Back
    assert hotkeys.is_typing_key(ord("A")) and hotkeys.is_typing_key(0x20)
    assert not hotkeys.is_typing_key(0x14)


# ------------------------------------------------------------------ gestures


def test_modifier_hold_starts_after_delay_and_stops_on_release() -> None:
    g = Gesture(hotkeys.resolve("ctrl_l"), "hold")
    assert g.key_down(0.0) == []
    assert g.tick(HOLD_DELAY_SEC / 2) == []
    assert g.key_down(0.2) == []                                  # auto-repeat ignored
    assert g.tick(HOLD_DELAY_SEC) == ["start"]
    assert g.key_up(2.0) == ["stop"]


def test_modifier_quick_tap_does_nothing_in_hold_mode() -> None:
    g = Gesture(hotkeys.resolve("ctrl_l"), "hold")
    g.key_down(0.0)
    assert g.key_up(0.1) == []
    assert g.pending_deadline() is None


def test_ctrl_c_never_records() -> None:
    g = Gesture(hotkeys.resolve("ctrl_l"), "hold")
    g.key_down(0.0)
    assert g.other_input(0.1) == []                               # "C" while Ctrl is down
    assert g.tick(1.0) == [] and g.key_up(1.1) == []


def test_shortcut_after_recording_started_cancels_it() -> None:
    g = Gesture(hotkeys.resolve("shift_l"), "hold")
    g.key_down(0.0)
    assert g.tick(0.5) == ["start"]
    assert g.other_input(0.8) == ["cancel"]
    assert g.key_up(1.0) == []


def test_non_modifier_keys_act_immediately() -> None:
    g = Gesture(hotkeys.resolve("caps_lock"), "hold")
    assert g.key_down(0.0) == ["start"]
    assert g.other_input(0.1) == []                               # typing while holding is fine
    assert g.key_up(3.0) == ["stop"]
    t = Gesture(hotkeys.resolve("mouse_x2"), "toggle")
    assert t.key_down(0.0) == ["toggle"] and t.key_up(0.1) == []


def test_toggle_mode_with_modifier_uses_a_clean_tap() -> None:
    g = Gesture(hotkeys.resolve("ctrl_l"), "toggle")
    g.key_down(0.0)
    assert g.key_up(0.15) == ["toggle"]
    g.key_down(1.0)
    g.other_input(1.05)                                           # Ctrl+V: not a toggle
    assert g.key_up(1.1) == []
    g.key_down(2.0)
    assert g.key_up(4.0) == []                                    # long hold: not a tap


# ------------------------------------------------------------------ hook filters


class _Hook:
    def __init__(self) -> None:
        self.suppressed = 0

    def suppress_event(self) -> None:
        self.suppressed += 1


def _listener(hotkey_id: str, mode: str = "hold") -> tuple[HotkeyListener, list[str], _Hook]:
    actions: list[str] = []
    listener = HotkeyListener(actions.append)
    listener.configure(hotkey_id, mode)
    hook = _Hook()
    listener._kb = hook  # noqa: SLF001
    return listener, actions, hook


def _kb(vk: int, flags: int = 0, scan: int = 0) -> SimpleNamespace:
    return SimpleNamespace(vkCode=vk, flags=flags, scanCode=scan)


def _drain(listener: HotkeyListener) -> None:
    while not listener._events.empty():  # noqa: SLF001
        listener._handle(listener._events.get())  # noqa: SLF001


def test_filter_routes_hotkey_and_ignores_injected_paste() -> None:
    listener, actions, hook = _listener("caps_lock")
    listener._keyboard_filter(WM_KEYDOWN, _kb(0x14))  # noqa: SLF001
    listener._keyboard_filter(WM_KEYUP, _kb(0x14))  # noqa: SLF001
    _drain(listener)
    assert actions == ["start", "stop"]
    assert hook.suppressed == 2                                   # Caps Lock never reaches Windows

    listener, actions, hook = _listener("ctrl_l")
    listener._keyboard_filter(WM_KEYDOWN, _kb(0xA2, flags=LLKHF_INJECTED))  # our own Ctrl+V  # noqa: SLF001
    listener._keyboard_filter(WM_KEYDOWN, _kb(0xA2, scan=0x21D))  # AltGr's fake Left Ctrl  # noqa: SLF001
    assert listener._events.empty() and hook.suppressed == 0  # noqa: SLF001


def test_filter_reports_other_keys_for_shortcut_detection() -> None:
    listener, actions, hook = _listener("ctrl_l")
    listener._keyboard_filter(WM_KEYDOWN, _kb(0xA2))  # noqa: SLF001
    listener._keyboard_filter(WM_KEYDOWN, _kb(ord("C")))  # noqa: SLF001
    _drain(listener)
    assert listener._gesture.chord and hook.suppressed == 0  # noqa: SLF001


def test_detect_key_reports_and_rejects_typing_keys() -> None:
    listener, _, hook = _listener("ctrl_l")
    results: list[tuple] = []
    listener.capture(lambda hotkey_id, label: results.append((hotkey_id, label)))
    listener._keyboard_filter(WM_KEYDOWN, _kb(0x7C))  # noqa: SLF001
    _drain(listener)
    assert results[-1][0] == "vk_0x7C" and hook.suppressed == 1

    listener.capture(lambda hotkey_id, label: results.append((hotkey_id, label)))
    listener._keyboard_filter(WM_KEYDOWN, _kb(ord("A")))  # noqa: SLF001
    _drain(listener)
    assert results[-1][0] is None and "typing" in results[-1][1]

    listener.capture(lambda hotkey_id, label: results.append((hotkey_id, label)))
    listener._mouse = _Hook()  # noqa: SLF001
    listener._mouse_filter(WM_XBUTTONDOWN, SimpleNamespace(flags=0, mouseData=2 << 16))  # noqa: SLF001
    _drain(listener)
    assert results[-1][0] == "mouse_x2"
