"""Floating pill at the bottom-center of the screen: status while dictating, and a small
always-visible handle (click to dictate, right-click for the menu) when idle.

It never takes keyboard focus, so text keeps going to the app you are typing in.
"""

from __future__ import annotations

import ctypes
import sys
import tkinter as tk
from ctypes import wintypes
from typing import Callable

from masri_flow.ui.host import UiHost

GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_TOPMOST = 0x00000008
SPI_GETWORKAREA = 0x0030

KEY_COLOR = "#010203"  # becomes transparent so the pill can have rounded ends

COLORS = {
    "bg": "#14171F",
    "border": "#2A3142",
    "text": "#F2F4F8",
    "muted": "#9AA4B8",
    "idle": "#4B5675",
    "recording": "#EF4444",
    "transcribing": "#F59E0B",
    "loading": "#38BDF8",
    "done": "#22C55E",
    "error": "#F43F5E",
}

# (width, height) in 96-dpi pixels
SIZE_ACTIVE = (340, 44)
SIZE_IDLE = (54, 10)
SIZE_IDLE_HOVER = (250, 32)


def _work_area_bottom_center(width: int, height: int, lift: int) -> tuple[int, int]:
    """Top-left corner that centers the pill just above the taskbar."""
    rect = wintypes.RECT()
    if sys.platform == "win32" and ctypes.windll.user32.SystemParametersInfoW(
        SPI_GETWORKAREA, 0, ctypes.byref(rect), 0
    ):
        left, right, bottom = rect.left, rect.right, rect.bottom
    else:  # pragma: no cover - non-Windows fallback
        left, right, bottom = 0, 1920, 1080
    return left + (right - left - width) // 2, bottom - height - lift


class StatusOverlay:
    """Thread-safe facade; all widget work happens on the UI thread."""

    def __init__(
        self,
        host: UiHost,
        on_click: Callable[[], None],
        on_open_settings: Callable[[], None],
        on_hide_pill: Callable[[], None],
        on_quit: Callable[[], None],
    ) -> None:
        self._host = host
        self._on_click = on_click
        self._on_open_settings = on_open_settings
        self._on_hide_pill = on_hide_pill
        self._on_quit = on_quit
        self._level = 0.0  # written from the audio thread, read by the UI ticker

        # UI-thread state
        self._win: tk.Toplevel | None = None
        self._canvas: tk.Canvas | None = None
        self._scale = 1.0
        self._state = "idle"
        self._message = ""
        self._progress: float | None = None
        self._hover = False
        self._idle_enabled = True
        self._hint = "Click or hold Right Ctrl to dictate"
        self._hide_job: str | None = None
        self._visible = False
        self._menu: tk.Menu | None = None

    # ------------------------------------------------------- thread-safe API

    def start(self, idle_pill: bool = True) -> None:
        self._idle_enabled = idle_pill
        self._host.post(self._build)

    def show(
        self,
        state: str,
        message: str,
        auto_hide_ms: int | None = None,
        progress: float | None = None,
    ) -> None:
        self._host.post(lambda: self._ui_show(state, message, auto_hide_ms, progress))

    def hide(self) -> None:
        self._host.post(self._ui_hide)

    def set_level(self, level: float) -> None:
        self._level = max(0.0, min(1.0, level))

    def set_idle_pill(self, enabled: bool) -> None:
        def apply() -> None:
            self._idle_enabled = enabled
            if self._state == "idle":
                self._ui_hide()

        self._host.post(apply)

    def set_hint(self, text: str) -> None:
        def apply() -> None:
            self._hint = text
            self._redraw()

        self._host.post(apply)

    def stop(self) -> None:
        def destroy() -> None:
            if self._win is not None:
                self._win.destroy()
                self._win = None

        self._host.post(destroy)

    # ------------------------------------------------------------ UI thread

    def _px(self, value: float) -> int:
        return int(round(value * self._scale))

    def _build(self) -> None:
        root = self._host.root
        assert root is not None
        self._scale = max(1.0, root.winfo_fpixels("1i") / 96.0)

        win = tk.Toplevel(root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=KEY_COLOR)
        try:
            win.attributes("-transparentcolor", KEY_COLOR)
        except tk.TclError:
            pass
        self._win = win

        canvas = tk.Canvas(win, bg=KEY_COLOR, highlightthickness=0, bd=0, cursor="hand2")
        canvas.pack(fill="both", expand=True)
        canvas.bind("<Enter>", self._on_enter)
        canvas.bind("<Leave>", self._on_leave)
        canvas.bind("<Button-1>", lambda _e: self._on_click())
        canvas.bind("<Button-3>", self._show_menu)
        self._canvas = canvas

        self._menu = tk.Menu(win, tearoff=0)
        self._menu.add_command(label="Open Masri Flow", command=self._on_open_settings)
        self._menu.add_command(label="Hide this pill", command=self._on_hide_pill)
        self._menu.add_separator()
        self._menu.add_command(label="Quit", command=self._on_quit)

        win.update_idletasks()
        if sys.platform == "win32":
            hwnd = int(win.wm_frame(), 16)
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(
                hwnd, GWL_EXSTYLE, style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST
            )

        self._host.add_ticker(self._tick)
        self._ui_hide()

    def _ui_show(self, state: str, message: str, auto_hide_ms: int | None, progress: float | None) -> None:
        if self._win is None:
            return
        self._cancel_hide()
        self._state, self._message, self._progress = state, message, progress
        self._visible = True
        self._redraw()
        if auto_hide_ms:
            self._hide_job = self._win.after(auto_hide_ms, self._ui_hide)

    def _ui_hide(self) -> None:
        if self._win is None:
            return
        self._cancel_hide()
        self._state, self._message, self._progress = "idle", "", None
        self._visible = self._idle_enabled
        self._redraw()

    def _cancel_hide(self) -> None:
        if self._hide_job is not None and self._win is not None:
            self._win.after_cancel(self._hide_job)
        self._hide_job = None

    def _on_enter(self, _event: object) -> None:
        self._hover = True
        if self._state == "idle":
            self._redraw()

    def _on_leave(self, _event: object) -> None:
        self._hover = False
        if self._state == "idle":
            self._redraw()

    def _show_menu(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        if self._menu is None:
            return
        try:
            self._menu.tk_popup(event.x_root, event.y_root)
        finally:
            self._menu.grab_release()

    def _current_size(self) -> tuple[int, int]:
        if self._state != "idle":
            return SIZE_ACTIVE
        return SIZE_IDLE_HOVER if self._hover else SIZE_IDLE

    def _rounded(self, x0: float, y0: float, x1: float, y1: float, fill: str, outline: str) -> None:
        assert self._canvas is not None
        r = (y1 - y0) / 2
        points = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y1, x1 - r, y1, x0 + r, y1, x0, y1, x0, y0]
        self._canvas.create_polygon(points, smooth=True, fill=fill, outline=outline, width=1)

    def _redraw(self) -> None:
        win, canvas = self._win, self._canvas
        if win is None or canvas is None:
            return
        if not self._visible:
            win.withdraw()
            return

        w, h = (self._px(v) for v in self._current_size())
        lift = 14 if self._state != "idle" else 6
        x, y = _work_area_bottom_center(w, h, self._px(lift))
        win.geometry(f"{w}x{h}+{x}+{y}")
        canvas.config(width=w, height=h)
        canvas.delete("all")
        self._rounded(0, 0, w - 1, h - 1, COLORS["bg"], COLORS["border"])

        if self._state == "idle":
            color = COLORS["idle"]
            if self._hover:
                self._dot(self._px(18), h / 2, 5, COLORS["done"])
                canvas.create_text(
                    self._px(32), h / 2, text=self._hint, anchor="w",
                    fill=COLORS["text"], font=("Segoe UI", 9),
                )
            else:
                self._dot(w / 2, h / 2, 2, color)
        else:
            self._dot(self._px(22), h / 2, 6, COLORS.get(self._state, COLORS["loading"]))
            text = self._message
            if len(text) > 46:
                text = text[:44] + "…"
            canvas.create_text(
                self._px(40), h / 2, text=text or "Masri Flow", anchor="w",
                fill=COLORS["text"], font=("Segoe UI", 10, "bold"),
            )
            if self._progress is not None:
                p = max(0.0, min(1.0, self._progress))
                y0 = h - self._px(5)
                canvas.create_rectangle(
                    self._px(14), y0, self._px(14) + int((w - self._px(28)) * p), y0 + self._px(2),
                    fill=COLORS.get(self._state, COLORS["loading"]), outline="",
                )
            self._draw_bars(w, h)

        win.deiconify()
        win.lift()

    def _dot(self, cx: float, cy: float, radius: float, color: str) -> None:
        assert self._canvas is not None
        r = self._px(radius)
        self._canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=color, outline="")

    def _draw_bars(self, w: int, h: int) -> None:
        assert self._canvas is not None
        recording = self._state == "recording"
        weights = (0.6, 0.9, 1.0, 0.85, 0.55)
        base_x = w - self._px(54)
        bottom = h - self._px(14)
        for i, weight in enumerate(weights):
            level = min(1.0, self._level * weight + 0.12) if recording else 0.0
            bar_h = self._px(3 + 11 * level)
            x0 = base_x + i * self._px(8)
            self._canvas.create_rectangle(
                x0, bottom - bar_h, x0 + self._px(4), bottom, tags="bar",
                fill=COLORS["recording"] if recording else COLORS["border"], outline="",
            )

    def _tick(self) -> None:
        """Animate the live mic-level bars while recording."""
        if self._canvas is None or self._state != "recording":
            return
        self._canvas.delete("bar")
        w, h = (self._px(v) for v in SIZE_ACTIVE)
        self._draw_bars(w, h)
