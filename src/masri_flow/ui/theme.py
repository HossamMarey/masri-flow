"""Central visual design system for Masri Flow.

Inspired by modern editorial SaaS dashboards, tuned for WCAG AA contrast and calm desktop ergonomics:
- Warm charcoal sidebar & dark accent surfaces (#232220)
- Warm off-white main canvas (#F6F6F3)
- Calm, desaturated pastel cards (#F9E6A7 butter yellow, #E6DAF7 soft lavender, #EAF5FD soft sky)
- Deep terracotta-coral primary actions (#C83E1F, 5.4:1 contrast with white)
- High-contrast dark charcoal active filter pills (#232220 with white text)
- Cairo typography bundled locally for crisp Arabic + English rendering
"""

from __future__ import annotations

import ctypes
import logging
import sys
from pathlib import Path
from typing import Any, Callable

import customtkinter as ctk
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------- Palette

# Shell & Dark surfaces
SIDEBAR_BG = "#232220"
SIDEBAR_HOVER = "#33312E"
SIDEBAR_ACTIVE_BG = "#F5D76E"
SIDEBAR_ACTIVE_FG = "#1A1918"
SIDEBAR_INACTIVE_FG = "#D8D5CF"
SIDEBAR_MUTED_FG = "#A19D96"

DARK_CARD_BG = "#232220"
DARK_CARD_TEXT = "#FFFFFF"
DARK_CARD_MUTED = "#C2BEB7"

# Canvas & Light surfaces
CANVAS_BG = "#F6F6F3"
CARD_BG = "#FFFFFF"
CARD_BORDER = "#2B2926"
SUBTLE_BORDER = "#D2CEC5"
INPUT_BG = "#FFFFFF"
INPUT_DISABLED_BG = "#ECEAE4"

# Calm desaturated pastel surfaces
PASTEL_YELLOW = "#F9E6A7"
PASTEL_YELLOW_SOFT = "#FBF3D5"
PASTEL_LAVENDER = "#E6DAF7"
PASTEL_LAVENDER_SOFT = "#F2ECFC"
PASTEL_SKY = "#CDE9FB"
PASTEL_SKY_SOFT = "#EAF5FD"

# Interactive & Text (WCAG AA+)
CORAL = "#C83E1F"             # 5.4:1 with white, 4.9:1 on light canvas
CORAL_HOVER = "#AE3317"       # 6.6:1 with white
CORAL_ON_DARK = "#F27D5E"     # 6.7:1 on #232220 dark sidebar
INK = "#1B1A18"
INK_HOVER = "#353330"
MUTED = "#5C5953"             # 6.4:1+ on light surfaces
PLACEHOLDER = "#6E6A63"       # 4.9:1 on white
DISABLED_FG = "#6E6A63"       # 4.9:1 on white
PILL_INACTIVE_BG = "#FFFFFF"
PILL_INACTIVE_HOVER = "#ECEAE4"

# Semantic colors (light surfaces — all >= 4.5:1 AA)
OK = "#15803D"
WARN = "#A14A07"
ERR = "#C81E1E"
INFO = "#0369A1"

# Semantic colors (dark surfaces like floating pill / dark API card)
OK_BRIGHT = "#4ADE80"
WARN_BRIGHT = "#F5D76E"
ERR_BRIGHT = "#FCA5A5"
INFO_BRIGHT = "#7DD3FC"

# ------------------------------------------------------------------- Typography

FONT_FAMILY = "Cairo"
_FONTS_LOADED = False
_FONT_ACTIVE_FAMILY = "Segoe UI"


def _fonts_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "assets" / "fonts"


def init_theme() -> None:
    """Configure CustomTkinter appearance and register bundled Cairo fonts."""
    global _FONTS_LOADED, _FONT_ACTIVE_FAMILY
    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")

    if _FONTS_LOADED:
        return
    _FONTS_LOADED = True

    font_dir = _fonts_dir()
    loaded_any = False
    if font_dir.is_dir():
        for ttf in sorted(font_dir.glob("*.ttf")):
            try:
                if sys.platform == "win32":
                    added = ctypes.windll.gdi32.AddFontResourceExW(str(ttf.resolve()), 0x10, 0)
                    if added > 0:
                        loaded_any = True
                else:
                    if ctk.FontManager.load_font(str(ttf.resolve())):
                        loaded_any = True
            except Exception:
                logger.debug("Could not load font %s", ttf, exc_info=True)
    if loaded_any:
        _FONT_ACTIVE_FAMILY = FONT_FAMILY
    else:
        logger.warning("Bundled Cairo fonts not found in %s; falling back to %s", font_dir, _FONT_ACTIVE_FAMILY)


def font_family() -> str:
    return _FONT_ACTIVE_FAMILY


def font(size: int = 13, weight: str = "normal") -> ctk.CTkFont:
    return ctk.CTkFont(family=_FONT_ACTIVE_FAMILY, size=size, weight=weight)


def set_window_icon(win: Any) -> None:
    """Show the Masri Flow mic in the title bar and taskbar instead of CustomTkinter's default.

    CTkToplevel sets its own icon about 200 ms after creation, so ours is applied after that.
    """

    def apply() -> None:
        try:
            from PIL import ImageTk

            from masri_flow.ui.tray import make_icon_image

            photos = [ImageTk.PhotoImage(make_icon_image("idle", size), master=win) for size in (64, 32, 16)]
            win.iconphoto(False, *photos)
            win._masri_icon_photos = photos  # keep a reference, or Tk drops the images
        except Exception:  # noqa: BLE001 - cosmetic only
            logger.debug("Could not set the window icon", exc_info=True)

    win.after(300, apply)


# ------------------------------------------------------------------ Crisp Icons


def _make_icon(draw_fn: Callable[[ImageDraw.ImageDraw, int, str], None], color: str, size: int = 20) -> ctk.CTkImage:
    """Render an antialiased 3x supersampled icon via Pillow."""
    scale = 3
    px = size * scale
    img = Image.new("RGBA", (px, px), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw_fn(draw, px, color)
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    return ctk.CTkImage(light_image=img, dark_image=img, size=(size, size))


def _draw_mode_icon(d: ImageDraw.ImageDraw, s: int, c: str) -> None:
    w = max(2, s // 11)
    pad = int(s * 0.14)
    gap = int(s * 0.10)
    box = (s - 2 * pad - gap) // 2
    r = max(3, box // 4)
    for row in range(2):
        for col in range(2):
            x0 = pad + col * (box + gap)
            y0 = pad + row * (box + gap)
            d.rounded_rectangle((x0, y0, x0 + box, y0 + box), radius=r, outline=c, width=w)


def _draw_mic_icon(d: ImageDraw.ImageDraw, s: int, c: str) -> None:
    w = max(2, s // 11)
    cx = s // 2
    mw = int(s * 0.30)
    d.rounded_rectangle((cx - mw // 2, int(s * 0.12), cx + mw // 2, int(s * 0.56)), radius=mw // 2, outline=c, width=w)
    aw = int(s * 0.56)
    d.arc((cx - aw // 2, int(s * 0.28), cx + aw // 2, int(s * 0.72)), start=0, end=180, fill=c, width=w)
    d.line((cx, int(s * 0.72), cx, int(s * 0.87)), fill=c, width=w)
    d.line((cx - int(s * 0.18), int(s * 0.87), cx + int(s * 0.18), int(s * 0.87)), fill=c, width=w)


def _draw_key_icon(d: ImageDraw.ImageDraw, s: int, c: str) -> None:
    w = max(2, s // 11)
    r = int(s * 0.21)
    cx, cy = int(s * 0.33), int(s * 0.50)
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=c, width=w)
    d.line((cx + r - 1, cy, int(s * 0.88), cy), fill=c, width=w)
    d.line((int(s * 0.72), cy, int(s * 0.72), cy + int(s * 0.18)), fill=c, width=w)
    d.line((int(s * 0.85), cy, int(s * 0.85), cy + int(s * 0.14)), fill=c, width=w)


def _draw_cloud_icon(d: ImageDraw.ImageDraw, s: int, c: str) -> None:
    w = max(2, s // 11)
    d.rounded_rectangle((int(s * 0.14), int(s * 0.44), int(s * 0.86), int(s * 0.78)), radius=int(s * 0.17), outline=c, width=w)
    d.arc((int(s * 0.26), int(s * 0.22), int(s * 0.68), int(s * 0.64)), start=180, end=360, fill=c, width=w)


def _draw_laptop_icon(d: ImageDraw.ImageDraw, s: int, c: str) -> None:
    w = max(2, s // 11)
    d.rounded_rectangle((int(s * 0.20), int(s * 0.20), int(s * 0.80), int(s * 0.66)), radius=int(s * 0.08), outline=c, width=w)
    d.line((int(s * 0.10), int(s * 0.78), int(s * 0.90), int(s * 0.78)), fill=c, width=w)


def _draw_brand_logo(d: ImageDraw.ImageDraw, s: int, c: str) -> None:
    d.rounded_rectangle((2, 2, s - 2, s - 2), radius=int(s * 0.28), fill=SIDEBAR_ACTIVE_BG)
    cx = s // 2
    bar_w = max(3, int(s * 0.10))
    heights = (0.28, 0.56, 0.40)
    offsets = (-0.22, 0.0, 0.22)
    for off, h_frac in zip(offsets, heights):
        x = int(cx + off * s)
        hh = int(s * h_frac / 2)
        d.rounded_rectangle((x - bar_w // 2, cx - hh, x + bar_w // 2, cx + hh), radius=bar_w // 2, fill=INK)


def icon(name: str, color: str = INK, size: int = 20) -> ctk.CTkImage:
    drawers = {
        "mode": _draw_mode_icon,
        "dictation": _draw_mic_icon,
        "keys": _draw_key_icon,
        "cloud": _draw_cloud_icon,
        "local": _draw_laptop_icon,
        "brand": _draw_brand_logo,
    }
    return _make_icon(drawers[name], color, size=size)


# ------------------------------------------------------------ Styled Primitives


def card(
    parent: Any,
    *,
    bg: str = CARD_BG,
    border_color: str = CARD_BORDER,
    border_width: int = 1,
    radius: int = 16,
) -> ctk.CTkFrame:
    return ctk.CTkFrame(
        parent,
        fg_color=bg,
        border_color=border_color,
        border_width=border_width,
        corner_radius=radius,
    )


def badge(
    parent: Any,
    text: str,
    *,
    bg: str = INK,
    fg: str = "#FFFFFF",
    border_color: str | None = None,
) -> ctk.CTkFrame:
    wrap = ctk.CTkFrame(
        parent,
        fg_color=bg,
        border_color=border_color or bg,
        border_width=1 if border_color else 0,
        corner_radius=8,
    )
    ctk.CTkLabel(
        wrap,
        text=text,
        text_color=fg,
        font=font(11, "bold"),
        height=20,
    ).pack(padx=10, pady=2)
    return wrap


def primary_button(
    parent: Any,
    text: str,
    command: Callable[[], None] | None = None,
    *,
    width: int = 120,
    height: int = 36,
) -> ctk.CTkButton:
    return ctk.CTkButton(
        parent,
        text=text,
        command=command,
        width=width,
        height=height,
        corner_radius=10,
        fg_color=CORAL,
        hover_color=CORAL_HOVER,
        text_color="#FFFFFF",
        text_color_disabled="#F5CFC6",
        font=font(13, "bold"),
    )


def dark_button(
    parent: Any,
    text: str,
    command: Callable[[], None] | None = None,
    *,
    width: int = 120,
    height: int = 36,
) -> ctk.CTkButton:
    return ctk.CTkButton(
        parent,
        text=text,
        command=command,
        width=width,
        height=height,
        corner_radius=10,
        fg_color=INK,
        hover_color=INK_HOVER,
        text_color="#FFFFFF",
        text_color_disabled="#C4C0B9",
        font=font(13, "bold"),
    )


def secondary_button(
    parent: Any,
    text: str,
    command: Callable[[], None] | None = None,
    *,
    width: int = 100,
    height: int = 36,
) -> ctk.CTkButton:
    return ctk.CTkButton(
        parent,
        text=text,
        command=command,
        width=width,
        height=height,
        corner_radius=10,
        fg_color=PILL_INACTIVE_BG,
        hover_color=PILL_INACTIVE_HOVER,
        border_color=CARD_BORDER,
        border_width=1,
        text_color=INK,
        text_color_disabled=DISABLED_FG,
        font=font(13, "bold"),
    )


def entry(parent: Any, **kwargs: Any) -> ctk.CTkEntry:
    defaults = dict(
        height=36,
        corner_radius=10,
        fg_color=INPUT_BG,
        border_color=CARD_BORDER,
        border_width=1,
        text_color=INK,
        placeholder_text_color=PLACEHOLDER,
        font=font(13),
    )
    defaults.update(kwargs)
    return ctk.CTkEntry(parent, **defaults)


def combobox(parent: Any, **kwargs: Any) -> ctk.CTkComboBox:
    defaults = dict(
        height=36,
        corner_radius=10,
        fg_color=INPUT_BG,
        border_color=CARD_BORDER,
        border_width=1,
        button_color=SIDEBAR_ACTIVE_BG,
        button_hover_color="#E8C654",
        dropdown_fg_color=CARD_BG,
        dropdown_hover_color=PASTEL_YELLOW_SOFT,
        dropdown_text_color=INK,
        text_color=INK,
        font=font(13),
        dropdown_font=font(13),
    )
    defaults.update(kwargs)
    return ctk.CTkComboBox(parent, **defaults)


def option_menu(parent: Any, **kwargs: Any) -> ctk.CTkOptionMenu:
    defaults = dict(
        height=36,
        corner_radius=10,
        fg_color="#EFECE4",
        button_color=SIDEBAR_ACTIVE_BG,
        button_hover_color="#E8C654",
        dropdown_fg_color=CARD_BG,
        dropdown_hover_color=PASTEL_YELLOW_SOFT,
        dropdown_text_color=INK,
        text_color=INK,
        font=font(13, "bold"),
        dropdown_font=font(13),
    )
    defaults.update(kwargs)
    return ctk.CTkOptionMenu(parent, **defaults)


class PillSelector(ctk.CTkFrame):
    """High-contrast filter-chip selector (charcoal active pill with white text, white outlined inactive)."""

    def __init__(
        self,
        parent: Any,
        *,
        values: list[str],
        variable: ctk.StringVar,
        command: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(parent, fg_color="transparent")
        self._variable = variable
        self._command = command
        self._buttons: dict[str, ctk.CTkButton] = {}
        for idx, val in enumerate(values):
            self.grid_columnconfigure(idx, weight=1, uniform="pill")
            btn = ctk.CTkButton(
                self,
                text=val,
                height=36,
                corner_radius=10,
                border_width=1,
                font=font(13, "bold"),
                command=lambda v=val: self._choose(v),
            )
            btn.grid(row=0, column=idx, sticky="we", padx=(0 if idx == 0 else 6, 0))
            self._buttons[val] = btn
        self._trace_id = variable.trace_add("write", lambda *_a: self._sync())
        self.bind("<Destroy>", self._on_destroy)
        self._sync()

    def _choose(self, value: str) -> None:
        self._variable.set(value)
        if self._command is not None:
            self._command(value)

    def _sync(self) -> None:
        if not self.winfo_exists():
            return
        current = self._variable.get()
        for val, btn in self._buttons.items():
            active = val == current
            btn.configure(
                fg_color=INK if active else PILL_INACTIVE_BG,
                hover_color=INK_HOVER if active else PILL_INACTIVE_HOVER,
                border_color=INK if active else "#B8B3A8",
                text_color="#FFFFFF" if active else INK,
            )

    def _on_destroy(self, event: Any) -> None:
        if event.widget is self:
            try:
                self._variable.trace_remove("write", self._trace_id)
            except Exception:
                pass


def segmented(
    parent: Any,
    *,
    values: list[str],
    variable: ctk.StringVar,
    command: Callable[[str], None] | None = None,
) -> PillSelector:
    return PillSelector(parent, values=values, variable=variable, command=command)


def switch(parent: Any, **kwargs: Any) -> ctk.CTkSwitch:
    defaults = dict(
        fg_color="#CCC7BD",
        progress_color=CORAL,
        button_color=INK,
        button_hover_color=INK_HOVER,
        text_color=INK,
        font=font(13),
    )
    defaults.update(kwargs)
    return ctk.CTkSwitch(parent, **defaults)


def progress_bar(parent: Any, **kwargs: Any) -> ctk.CTkProgressBar:
    defaults = dict(
        height=8,
        corner_radius=4,
        fg_color="#E0DCD2",
        progress_color=INK,
    )
    defaults.update(kwargs)
    return ctk.CTkProgressBar(parent, **defaults)
