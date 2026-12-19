"""System tray icon with quick switches; everything else lives in the Settings window."""

from __future__ import annotations

from typing import Any, Callable

import pystray
from PIL import Image, ImageDraw
from pystray import Menu, MenuItem

from masri_flow import paths
from masri_flow.config import MODELS, AppSettings, hotkey_label

STATE_COLORS = {
    "idle": (35, 34, 32),           # Warm charcoal (matches sidebar)
    "recording": (250, 100, 60),    # Coral-orange
    "transcribing": (250, 212, 91), # Butter yellow
    "loading": (125, 211, 252),     # Sky blue
    "error": (244, 63, 94),         # Rose
}

GLYPH_COLORS = {
    "idle": (250, 212, 91),         # Butter yellow mic on charcoal
    "recording": (255, 255, 255),
    "transcribing": (27, 26, 24),   # Dark ink on yellow
    "loading": (27, 26, 24),        # Dark ink on sky
    "error": (255, 255, 255),
}


def make_icon_image(state: str = "idle", size: int = 64) -> Image.Image:
    """The mic icon, drawn on a 64-unit grid and scaled to ``size`` pixels (the .exe icon uses 256)."""
    k = size / 64

    def s(*values: float) -> tuple[int, ...]:
        return tuple(round(v * k) for v in values)

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bg = STATE_COLORS.get(state, STATE_COLORS["idle"])
    fg = GLYPH_COLORS.get(state, (255, 255, 255))
    width = max(1, round(4 * k))
    draw.rounded_rectangle(s(4, 4, 60, 60), radius=round(18 * k), fill=bg)
    # Simple microphone glyph
    draw.rounded_rectangle(s(24, 14, 40, 36), radius=round(8 * k), fill=fg)
    draw.arc(s(18, 22, 46, 44), start=0, end=180, fill=fg, width=width)
    draw.line(s(32, 44, 32, 52), fill=fg, width=width)
    draw.line(s(23, 52, 41, 52), fill=fg, width=width)
    return img


class TrayController:
    """Windows notification-area icon. ``on_update(**changes)`` applies setting changes."""

    def __init__(
        self,
        settings: AppSettings,
        on_update: Callable[..., None],
        is_downloaded: Callable[[str], bool],
        on_open_settings: Callable[[], None],
        on_copy_last: Callable[[], None],
        on_quit: Callable[[], None],
    ) -> None:
        self._settings = settings
        self._on_update = on_update
        self._is_downloaded = is_downloaded
        self._on_open_settings = on_open_settings
        self._on_copy_last = on_copy_last
        self._on_quit = on_quit
        self._icon = pystray.Icon(
            paths.APP_NAME,
            icon=make_icon_image("loading"),
            title=f"{paths.APP_DISPLAY_NAME} — Loading...",
            menu=self._build_menu(),
        )

    # ------------------------------------------------------------------ menu

    def _set(self, **changes: Any) -> Callable:
        return lambda icon, item: self._on_update(**changes)

    def _is(self, field: str, value: Any) -> Callable:
        return lambda item: getattr(self._settings, field) == value

    def _build_menu(self) -> Menu:
        s = self._settings
        speech_items = [
            MenuItem(lambda item: f"Cloud — Gemini ({s.cloud_model})", self._set(processing_mode="cloud"),
                     checked=self._is("processing_mode", "cloud"), radio=True),
            Menu.SEPARATOR,
            MenuItem("Local (offline):", None, enabled=False),
            *[
                MenuItem(f"   {spec.label}", self._set(processing_mode="local", model_id=spec.id),
                         checked=lambda item, m=spec.id: s.processing_mode == "local" and s.model_id == m,
                         enabled=lambda item, m=spec.id: self._is_downloaded(m), radio=True)
                for spec in MODELS.values()
            ],
            MenuItem("   Download models…", lambda icon, item: self._on_open_settings()),
        ]
        mode_items = [
            MenuItem(lambda item: f"Hold {hotkey_label(s.hotkey)} to talk", self._set(mode="hold"),
                     checked=self._is("mode", "hold"), radio=True),
            MenuItem(lambda item: f"Press {hotkey_label(s.hotkey)} to start / stop", self._set(mode="toggle"),
                     checked=self._is("mode", "toggle"), radio=True),
        ]
        return Menu(
            MenuItem("Settings…", lambda icon, item: self._on_open_settings(), default=True),
            Menu.SEPARATOR,
            MenuItem("Processing mode", Menu(*speech_items)),
            MenuItem("Recording mode", Menu(*mode_items)),
            MenuItem("Enhance local text with Cloud AI",
                     lambda icon, item: self._on_update(local_enhance_with_ai=not s.local_enhance_with_ai),
                     checked=lambda item: s.local_enhance_with_ai,
                     enabled=lambda item: s.processing_mode == "local"),
            MenuItem("Show floating pill", lambda icon, item: self._on_update(show_idle_pill=not s.show_idle_pill),
                     checked=lambda item: s.show_idle_pill),
            Menu.SEPARATOR,
            MenuItem("Copy last transcript", lambda icon, item: self._on_copy_last()),
            MenuItem("Quit", lambda icon, item: self._on_quit()),
        )

    # ------------------------------------------------------------------ state

    def set_state(self, state: str, tooltip: str) -> None:
        self._icon.icon = make_icon_image(state)
        self._icon.title = f"{paths.APP_DISPLAY_NAME} — {tooltip}"[:120]
        self.refresh()

    def refresh(self) -> None:
        try:
            self._icon.update_menu()
        except Exception:
            pass

    def run(self) -> None:
        self._icon.run()

    def stop(self) -> None:
        self._icon.stop()
