"""Dictation hotkeys: the keys / mouse buttons offered in Settings, identified by Windows virtual-key
codes (low-level hooks report left and right modifiers separately).

Ids are stable strings saved in settings.json: a name from :data:`HOTKEYS`, or ``vk_0xNN`` for any
other key picked with "Detect key…".
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass

DEFAULT_HOTKEY = "ctrl_l"

VK_LCONTROL, VK_RCONTROL = 0xA2, 0xA3
VK_LSHIFT, VK_RSHIFT = 0xA0, 0xA1
VK_LMENU, VK_RMENU = 0xA4, 0xA5  # Alt
MODIFIER_VKS = {VK_LCONTROL, VK_RCONTROL, VK_LSHIFT, VK_RSHIFT, VK_LMENU, VK_RMENU}
ALT_VKS = {VK_LMENU, VK_RMENU}

MOUSE_X1, MOUSE_X2 = 1, 2


@dataclass(frozen=True)
class HotkeySpec:
    id: str
    label: str
    vk: int | None = None            # keyboard key
    mouse_button: int | None = None  # 1 = X1 (back), 2 = X2 (forward)

    @property
    def is_modifier(self) -> bool:
        """Ctrl / Shift / Alt: also used in shortcuts, so they need a short hold and ignore combos."""
        return self.vk in MODIFIER_VKS

    @property
    def is_alt(self) -> bool:
        return self.vk in ALT_VKS

    @property
    def suppress(self) -> bool:
        """Keep the key from reaching Windows (Caps Lock won't toggle, the side button won't go Back).

        Modifiers are never suppressed, so Ctrl+C and friends keep working."""
        return not self.is_modifier


def _spec(id: str, label: str, vk: int | None = None, mouse: int | None = None) -> HotkeySpec:
    return HotkeySpec(id, label, vk, mouse)


# Shown in Settings in this order.
HOTKEYS: dict[str, HotkeySpec] = {
    s.id: s
    for s in [
        _spec("ctrl_l", "Left Ctrl", VK_LCONTROL),
        _spec("ctrl_r", "Right Ctrl", VK_RCONTROL),
        _spec("alt_l", "Left Alt", VK_LMENU),
        _spec("alt_r", "Right Alt", VK_RMENU),
        _spec("shift_l", "Left Shift", VK_LSHIFT),
        _spec("shift_r", "Right Shift", VK_RSHIFT),
        _spec("caps_lock", "Caps Lock", 0x14),
        _spec("scroll_lock", "Scroll Lock", 0x91),
        _spec("num_lock", "Num Lock", 0x90),
        _spec("pause", "Pause / Break", 0x13),
        _spec("insert", "Insert", 0x2D),
        _spec("menu", "Menu (≡) key", 0x5D),
        *[_spec(f"f{n}", f"F{n}", 0x6F + n) for n in range(1, 13)],
        _spec("mouse_x1", "Mouse side button (Back)", mouse=MOUSE_X1),
        _spec("mouse_x2", "Mouse side button (Forward)", mouse=MOUSE_X2),
    ]
}

# Names used by older versions (pynput key names) that differ from the ids above.
_ALIASES = {"ctrl": "ctrl_l", "shift": "shift_l", "alt": "alt_l", "alt_gr": "alt_r"}

# Keys that are needed for typing; "Detect key…" refuses them.
_TYPING_VKS = (
    {0x08, 0x09, 0x0D, 0x1B, 0x20, 0x2E, 0x5B, 0x5C}
    | set(range(0x21, 0x29))    # Page Up/Down, End, Home, arrows
    | set(range(0x30, 0x3A))    # digits
    | set(range(0x41, 0x5B))    # letters
    | set(range(0xBA, 0xC1))    # ; = , - . / `
    | set(range(0xDB, 0xE0))    # [ \ ] '
    | {0xE2}
)


def vk_id(vk: int) -> str:
    for spec in HOTKEYS.values():
        if spec.vk == vk:
            return spec.id
    return f"vk_0x{vk:02X}"


def mouse_id(button: int) -> str:
    return "mouse_x1" if button == MOUSE_X1 else "mouse_x2"


def is_typing_key(vk: int) -> bool:
    return vk in _TYPING_VKS


def _key_name(vk: int) -> str:
    """Windows' own name for a key (e.g. "Num 0", "F13"), falling back to the hex code."""
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            scan = user32.MapVirtualKeyW(vk, 0)
            buffer = ctypes.create_unicode_buffer(64)
            if scan and user32.GetKeyNameTextW(scan << 16, buffer, 64):
                return buffer.value
        except Exception:
            pass
    return f"Key 0x{vk:02X}"


def resolve(hotkey_id: str) -> HotkeySpec:
    """Spec for a saved id; unknown ids fall back to the default."""
    key = _ALIASES.get(hotkey_id.strip().lower(), hotkey_id.strip().lower())
    if key in HOTKEYS:
        return HOTKEYS[key]
    if key.startswith("vk_0x"):
        try:
            vk = int(key[5:], 16)
        except ValueError:
            vk = 0
        if 0 < vk < 0xFF:
            return HotkeySpec(f"vk_0x{vk:02X}", _key_name(vk), vk)
    return HOTKEYS[DEFAULT_HOTKEY]


def hotkey_label(hotkey_id: str) -> str:
    return resolve(hotkey_id).label
