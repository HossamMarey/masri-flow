"""Settings window (CustomTkinter). Lives on the shared UI thread owned by :class:`UiHost`.

The form edits a *draft*; nothing changes until Save. Exceptions that act immediately: API keys
(saved straight to the Credential Manager) and model / GPU-runtime downloads.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import webbrowser
from pathlib import Path
from tkinter import filedialog
from typing import Callable

import customtkinter as ctk

from masri_flow import paths, secrets_store
from masri_flow.config import (
    GEMINI_AUDIO_MODELS,
    HOTKEYS,
    LLM_MODELS_BY_PROVIDER,
    MODELS,
    AppSettings,
)
from masri_flow.hotkeys import resolve as resolve_hotkey
from masri_flow.local.model_manager import ModelManager
from masri_flow.local.runtime_pack import GpuRuntimePack
from masri_flow.ui import theme
from masri_flow.ui.host import UiHost
from masri_flow.ui.model_manager_view import GpuRuntimeView, ModelManagerView

logger = logging.getLogger(__name__)

TestCallback = Callable[[AppSettings], tuple[bool, str]]

GEMINI_KEY_URL = "https://aistudio.google.com/apikey"
TABS = ("Mode", "Dictation", "API keys")

TAB_META = {
    "Mode": ("mode", "Processing Mode", "Choose between fast Gemini Cloud or private Local offline models."),
    "Dictation": ("dictation", "Dictation & Shortcuts", "Configure your trigger key, language behavior, and app preferences."),
    "API keys": ("keys", "API Keys", "Stored securely in Windows Credential Manager — never written to disk."),
}

MODE_LABELS = {"hold": "Hold to talk", "toggle": "Press to start / stop"}
LANGUAGE_LABELS = {"auto": "Auto (Arabic + English)", "ar": "Arabic only"}
DEVICE_LABELS = {"cuda": "GPU (CUDA)", "cpu": "CPU"}
CODEC_LABELS = {"auto": "Auto", "opus": "Opus", "mp3": "MP3"}
PROVIDER_LABELS = {p: label for p, (label, _) in secrets_store.PROVIDERS.items()}


def _invert(mapping: dict[str, str]) -> dict[str, str]:
    return {v: k for k, v in mapping.items()}


class SettingsWindow:
    """Thread-safe facade: ``open()`` and ``refresh()`` can be called from any thread."""

    def __init__(
        self,
        host: UiHost,
        settings: AppSettings,
        models: ModelManager,
        gpu_pack: GpuRuntimePack,
        gpu_present: Callable[[], bool],
        on_save: Callable[[AppSettings], None],
        on_test_cloud: TestCallback,
        on_test_enhancer: TestCallback,
        active_local_model: Callable[[], str | None],
        on_keys_changed: Callable[[], None],
        on_capture_hotkey: Callable[[Callable[[str | None, str], None]], None] | None = None,
        on_cancel_capture: Callable[[], None] | None = None,
    ) -> None:
        self._host = host
        self._live = settings
        self._models = models
        self._gpu_pack = gpu_pack
        self._gpu_present = gpu_present
        self._on_save = on_save
        self._on_test_cloud = on_test_cloud
        self._on_test_enhancer = on_test_enhancer
        self._active_local_model = active_local_model
        self._on_keys_changed = on_keys_changed
        self._on_capture_hotkey = on_capture_hotkey
        self._on_cancel_capture = on_cancel_capture
        self._hotkey_id = ""  # id behind the hotkey dropdown (may be a detected custom key)

        self._win: ctk.CTkToplevel | None = None
        self._vars: dict[str, ctk.Variable] = {}
        self._key_rows: dict[str, dict[str, ctk.CTkBaseClass]] = {}
        self._model_view: ModelManagerView | None = None
        self._active_tab = "Mode"
        self._nav_buttons: dict[str, ctk.CTkButton] = {}
        self._nav_icons_active: dict[str, ctk.CTkImage] = {}
        self._nav_icons_inactive: dict[str, ctk.CTkImage] = {}
        self._pages: dict[str, ctk.CTkScrollableFrame] = {}

    # ------------------------------------------------------------ thread-safe

    def open(self, tab: str | None = None) -> None:
        self._host.post(lambda: self._ui_open(tab))

    def refresh(self) -> None:
        self._host.post(lambda: self._load_form(self._live) if self._win is not None else None)

    # ------------------------------------------------------------- UI thread

    def _ui_open(self, tab: str | None) -> None:
        if self._win is None or not self._win.winfo_exists():
            self._build()
            self._load_form(self._live)
        else:
            self._load_form(self._live)
            self._win.deiconify()
        self._win.lift()
        self._win.after(250, self._win.lift)  # CTkToplevel sometimes opens behind other windows
        self._win.after(300, self._win.focus_force)
        if tab in TABS:
            self._select_tab(tab)

    def _build(self) -> None:
        root = self._host.root
        assert root is not None
        win = ctk.CTkToplevel(root)
        win.title(f"{paths.APP_DISPLAY_NAME} — Settings")
        win.geometry("920x748")
        win.minsize(780, 600)
        win.configure(fg_color=theme.SIDEBAR_BG)
        win.protocol("WM_DELETE_WINDOW", self._close)
        theme.set_window_icon(win)
        self._win = win
        self._vars = {}
        self._key_rows = {}
        self._nav_buttons = {}
        self._pages = {}

        # Shell layout: dark left sidebar rail + rounded warm-white main canvas
        win.grid_columnconfigure(0, weight=0)
        win.grid_columnconfigure(1, weight=1)
        win.grid_rowconfigure(0, weight=1)

        # ---- Left Sidebar ----
        sidebar = ctk.CTkFrame(win, width=196, fg_color=theme.SIDEBAR_BG, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        brand_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        brand_row.pack(fill="x", padx=16, pady=(22, 24))
        self._brand_icon = theme.icon("brand", size=34)
        ctk.CTkLabel(brand_row, text="", image=self._brand_icon).pack(side="left", padx=(0, 10))
        brand_text = ctk.CTkFrame(brand_row, fg_color="transparent")
        brand_text.pack(side="left")
        ctk.CTkLabel(
            brand_text, text="Masri", text_color="#FFFFFF",
            font=theme.font(16, "bold"), anchor="w", height=18,
        ).pack(side="left")
        ctk.CTkLabel(
            brand_text, text=" Flow", text_color=theme.CORAL_ON_DARK,
            font=theme.font(16, "bold"), anchor="w", height=18,
        ).pack(side="left")

        nav_wrap = ctk.CTkFrame(sidebar, fg_color="transparent")
        nav_wrap.pack(fill="x", padx=12)
        for name in TABS:
            icon_key = TAB_META[name][0]
            self._nav_icons_active[name] = theme.icon(icon_key, color=theme.SIDEBAR_ACTIVE_FG, size=18)
            self._nav_icons_inactive[name] = theme.icon(icon_key, color=theme.SIDEBAR_INACTIVE_FG, size=18)
            btn = ctk.CTkButton(
                nav_wrap,
                text=f"  {name}",
                image=self._nav_icons_inactive[name],
                compound="left",
                anchor="w",
                height=44,
                corner_radius=12,
                fg_color="transparent",
                hover_color=theme.SIDEBAR_HOVER,
                text_color=theme.SIDEBAR_INACTIVE_FG,
                font=theme.font(14, "bold"),
                command=lambda n=name: self._select_tab(n),
            )
            btn.pack(fill="x", pady=4)
            self._nav_buttons[name] = btn

        # Version & subtle footer in sidebar
        ctk.CTkLabel(
            sidebar,
            text=f"v{paths.APP_VERSION}",
            text_color=theme.SIDEBAR_MUTED_FG,
            font=theme.font(12),
        ).pack(side="bottom", anchor="w", padx=20, pady=18)

        # ---- Right Main Canvas ----
        canvas = ctk.CTkFrame(win, fg_color=theme.CANVAS_BG, corner_radius=20)
        canvas.grid(row=0, column=1, sticky="nsew", padx=(0, 10), pady=10)
        canvas.grid_columnconfigure(0, weight=1)
        canvas.grid_rowconfigure(1, weight=1)

        # Top page header
        header = ctk.CTkFrame(canvas, fg_color="transparent")
        header.grid(row=0, column=0, sticky="we", padx=24, pady=(14, 4))
        header.grid_columnconfigure(0, weight=1)
        self._page_title = ctk.CTkLabel(
            header, text="Processing Mode", text_color=theme.INK,
            font=theme.font(22, "bold"), anchor="w",
        )
        self._page_title.grid(row=0, column=0, sticky="w")
        self._page_subtitle = ctk.CTkLabel(
            header, text="", text_color=theme.MUTED,
            font=theme.font(13), anchor="w",
        )
        self._page_subtitle.grid(row=1, column=0, sticky="w", pady=(0, 2))

        # Stacked scrollable pages
        page_host = ctk.CTkFrame(canvas, fg_color="transparent")
        page_host.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 4))
        page_host.grid_columnconfigure(0, weight=1)
        page_host.grid_rowconfigure(0, weight=1)

        for name in TABS:
            sf = ctk.CTkScrollableFrame(
                page_host,
                fg_color="transparent",
                scrollbar_button_color="#CFCBC2",
                scrollbar_button_hover_color="#B2AEA4",
            )
            sf.grid(row=0, column=0, sticky="nsew")
            sf.grid_columnconfigure(0, weight=1)
            self._pages[name] = sf

        self._build_mode(self._pages["Mode"])
        self._build_dictation(self._pages["Dictation"])
        self._build_keys(self._pages["API keys"])

        # Footer action bar
        footer_bar = ctk.CTkFrame(canvas, fg_color=theme.CARD_BG, corner_radius=14,
                                  border_width=1, border_color=theme.SUBTLE_BORDER)
        footer_bar.grid(row=2, column=0, sticky="we", padx=22, pady=(6, 16))
        self._status = ctk.CTkLabel(
            footer_bar, text="", text_color=theme.MUTED,
            font=theme.font(13, "bold"), anchor="w",
        )
        self._status.pack(side="left", padx=14, pady=10)
        theme.secondary_button(footer_bar, "Close", self._close, width=92, height=36).pack(
            side="right", padx=(6, 12), pady=8)
        theme.primary_button(footer_bar, "Save changes", self._save, width=132, height=36).pack(
            side="right", padx=4, pady=8)

        self._select_tab("Mode")

    def _select_tab(self, name: str) -> None:
        if name not in TABS:
            return
        self._active_tab = name
        _icon_key, title, subtitle = TAB_META[name]
        self._page_title.configure(text=title)
        self._page_subtitle.configure(text=subtitle)
        for tab_name, btn in self._nav_buttons.items():
            active = tab_name == name
            btn.configure(
                fg_color=theme.SIDEBAR_ACTIVE_BG if active else "transparent",
                hover_color="#E8C654" if active else theme.SIDEBAR_HOVER,
                text_color=theme.SIDEBAR_ACTIVE_FG if active else theme.SIDEBAR_INACTIVE_FG,
                image=self._nav_icons_active[tab_name] if active else self._nav_icons_inactive[tab_name],
            )
            if active:
                self._pages[tab_name].grid()
            else:
                self._pages[tab_name].grid_remove()

    def _close(self) -> None:
        if self._on_cancel_capture is not None:
            self._on_cancel_capture()
        if self._win is not None:
            self._win.destroy()
        self._win = None
        self._model_view = None

    # ----------------------------------------------------------- layout helpers

    @staticmethod
    def _card_section(
        parent: ctk.CTkFrame,
        title: str,
        row: int,
        *,
        subtitle: str = "",
        bg: str = theme.CARD_BG,
        border_color: str = theme.CARD_BORDER,
        badge_text: str = "",
        badge_bg: str = theme.INK,
        badge_fg: str = "#FFFFFF",
    ) -> tuple[ctk.CTkFrame, int]:
        """Create a bordered card container with a bold title header and return (inner_body, next_row)."""
        box = theme.card(parent, bg=bg, border_color=border_color, border_width=1, radius=16)
        box.grid(row=row, column=0, sticky="we", padx=6, pady=(0, 10))
        box.grid_columnconfigure(0, weight=1)

        head = ctk.CTkFrame(box, fg_color="transparent")
        head.grid(row=0, column=0, sticky="we", padx=18, pady=(11, 1))
        ctk.CTkLabel(
            head, text=title, text_color=theme.INK,
            font=theme.font(15, "bold"), anchor="w",
        ).pack(side="left")
        if badge_text:
            theme.badge(head, badge_text, bg=badge_bg, fg=badge_fg).pack(side="right")

        next_inner = 1
        if subtitle:
            ctk.CTkLabel(
                box, text=subtitle, text_color=theme.MUTED,
                font=theme.font(12), justify="left", wraplength=590, anchor="w",
            ).grid(row=next_inner, column=0, sticky="w", padx=18, pady=(0, 4))
            next_inner += 1

        body = ctk.CTkFrame(box, fg_color="transparent")
        body.grid(row=next_inner, column=0, sticky="we", padx=18, pady=(2, 12))
        body.grid_columnconfigure(1, weight=1)
        return body, row + 1

    @staticmethod
    def _hint(parent: ctk.CTkFrame, text: str, row: int, *, wrap: int = 580) -> int:
        ctk.CTkLabel(
            parent, text=text, text_color=theme.MUTED,
            font=theme.font(12), justify="left", wraplength=wrap, anchor="w",
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 6))
        return row + 1

    def _switch(
        self,
        parent: ctk.CTkFrame,
        key: str,
        text: str,
        row: int,
        command: Callable[[], None] | None = None,
    ) -> int:
        var = ctk.BooleanVar()
        self._vars[key] = var
        theme.switch(parent, text=text, variable=var, onvalue=True, offvalue=False, command=command).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=5)
        return row + 1

    @staticmethod
    def _labelled(parent: ctk.CTkFrame, label: str, widget: ctk.CTkBaseClass, row: int) -> int:
        ctk.CTkLabel(
            parent, text=label, text_color=theme.INK,
            font=theme.font(13, "bold"), anchor="w",
        ).grid(row=row, column=0, sticky="w", padx=(0, 16), pady=6)
        widget.grid(row=row, column=1, columnspan=2, sticky="we", pady=6)
        return row + 1

    def _test_row(
        self,
        parent: ctk.CTkFrame,
        row: int,
        command: Callable[[], None],
    ) -> tuple[ctk.CTkButton, ctk.CTkLabel]:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=row, column=0, columnspan=3, sticky="we", pady=(8, 2))
        button = theme.dark_button(frame, "Test connection", command, width=146, height=36)
        button.pack(side="left")
        label = ctk.CTkLabel(
            frame, text="", text_color=theme.MUTED,
            font=theme.font(12, "bold"), wraplength=420, justify="left", anchor="w",
        )
        label.pack(side="left", padx=12)
        return button, label

    # -------------------------------------------------------------- Mode tab

    def _build_mode(self, f: ctk.CTkScrollableFrame) -> None:
        self._vars["processing_mode"] = ctk.StringVar(value="cloud")

        # Top mode picker: two signature pastel cards (Yellow = Cloud, Lavender = Local)
        picker = ctk.CTkFrame(f, fg_color="transparent")
        picker.grid(row=0, column=0, sticky="we", padx=6, pady=(2, 10))
        picker.grid_columnconfigure((0, 1), weight=1, uniform="mode")

        self._cloud_card = self._build_mode_card(
            picker,
            col=0,
            mode_id="cloud",
            bg=theme.PASTEL_YELLOW,
            badge_text="Recommended",
            title="Cloud (Gemini)",
            desc="Fastest & highest accuracy for Egyptian + English. Audio is silence-trimmed and compressed.",
            padx=(0, 7),
        )
        self._local_card = self._build_mode_card(
            picker,
            col=1,
            mode_id="local",
            bg=theme.PASTEL_LAVENDER,
            badge_text="Offline & Private",
            title="Local (on this PC)",
            desc="Audio never leaves your computer. Download a Whisper model once and dictate offline.",
            padx=(7, 0),
        )

        # --- Cloud panel ---
        cloud = ctk.CTkFrame(f, fg_color="transparent")
        cloud.grid(row=1, column=0, sticky="we")
        cloud.grid_columnconfigure(0, weight=1)
        self._cloud_panel = cloud

        c_body, cr = self._card_section(
            cloud,
            "Gemini Configuration",
            0,
            subtitle="Gemini transcribes and cleans up Egyptian Arabic + English in one step — keeping English terms, digits, and punctuation crisp.",
        )
        self._vars["cloud_model"] = ctk.StringVar()
        r = self._labelled(
            c_body, "Gemini model",
            theme.combobox(c_body, values=GEMINI_AUDIO_MODELS, variable=self._vars["cloud_model"]), 0,
        )
        self._vars["upload_codec"] = ctk.StringVar()
        r = self._labelled(
            c_body, "Upload format",
            theme.segmented(c_body, values=list(CODEC_LABELS.values()), variable=self._vars["upload_codec"]), r,
        )
        self._hint(c_body, "Auto sends Opus (smallest) and switches to MP3 automatically if Gemini refuses it.", r)

        # Cloud Key & Connection card (dark charcoal accent card like Learnify's right spotlight!)
        key_card = theme.card(cloud, bg=theme.DARK_CARD_BG, border_color=theme.DARK_CARD_BG, border_width=1, radius=16)
        key_card.grid(row=cr, column=0, sticky="we", padx=6, pady=(0, 14))
        key_card.grid_columnconfigure(0, weight=1)

        top_k = ctk.CTkFrame(key_card, fg_color="transparent")
        top_k.grid(row=0, column=0, sticky="we", padx=18, pady=(12, 4))
        theme.badge(top_k, "Gemini API", bg=theme.PASTEL_YELLOW, fg=theme.INK).pack(side="left")
        self._cloud_key_label = ctk.CTkLabel(
            top_k, text="", text_color=theme.DARK_CARD_TEXT,
            font=theme.font(13, "bold"), anchor="w",
        )
        self._cloud_key_label.pack(side="left", padx=12)

        btn_row = ctk.CTkFrame(key_card, fg_color="transparent")
        btn_row.grid(row=1, column=0, sticky="we", padx=18, pady=(4, 8))
        self._cloud_test_btn = theme.primary_button(btn_row, "Test connection", self._test_cloud, width=148, height=36)
        self._cloud_test_btn.pack(side="left")
        ctk.CTkButton(
            btn_row, text="Manage API key", width=128, height=36, corner_radius=10,
            fg_color="#353330", hover_color="#47443F", text_color="#FFFFFF",
            font=theme.font(13, "bold"),
            command=lambda: self._select_tab("API keys"),
        ).pack(side="left", padx=8)
        ctk.CTkButton(
            btn_row, text="Get a free key ↗", width=132, height=36, corner_radius=10,
            fg_color="transparent", hover_color="#353330", border_width=1, border_color="#57534D",
            text_color="#E7E5E0", font=theme.font(13, "bold"),
            command=lambda: webbrowser.open(GEMINI_KEY_URL),
        ).pack(side="left")

        self._cloud_test_label = ctk.CTkLabel(
            key_card, text="", text_color=theme.DARK_CARD_MUTED,
            font=theme.font(12, "bold"), wraplength=580, justify="left", anchor="w",
        )
        self._cloud_test_label.grid(row=2, column=0, sticky="w", padx=18, pady=(0, 12))

        # --- Local panel ---
        local = ctk.CTkFrame(f, fg_color="transparent")
        local.grid(row=1, column=0, sticky="we")
        local.grid_columnconfigure(0, weight=1)
        self._local_panel = local

        hw_body, lr = self._card_section(
            local,
            "Hardware & Runtime",
            0,
            subtitle="Run faster-whisper on your NVIDIA GPU for instant results, or fall back to CPU.",
        )
        self._vars["device"] = ctk.StringVar()
        self._device_button = theme.segmented(
            hw_body, values=list(DEVICE_LABELS.values()), variable=self._vars["device"],
        )
        hr = self._labelled(hw_body, "Run on", self._device_button, 0)
        if self._gpu_present():
            GpuRuntimeView(hw_body, self._host, self._gpu_pack).grid(
                row=hr, column=0, columnspan=3, sticky="we", pady=(8, 2),
            )
        else:
            self._hint(hw_body, "No NVIDIA GPU detected: local models will run on the CPU.", hr)

        models_body, lr = self._card_section(
            local,
            "Local Whisper Models",
            lr,
            subtitle="Download a model once, then select it for offline dictation.",
        )
        models_body.grid_columnconfigure(0, weight=1)
        models_body.grid_columnconfigure(1, weight=0)
        self._vars["model_id"] = ctk.StringVar()
        self._model_view = ModelManagerView(
            models_body, self._host, self._models, self._vars["model_id"], self._active_local_model,
        )
        self._model_view.grid(row=0, column=0, columnspan=3, sticky="we")

        # Models folder row inside the same card
        folder_wrap = ctk.CTkFrame(models_body, fg_color="transparent")
        folder_wrap.grid(row=1, column=0, columnspan=3, sticky="we", pady=(12, 0))
        folder_wrap.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            folder_wrap, text="Models folder", text_color=theme.INK, font=theme.font(13, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=(0, 12))
        self._vars["models_dir"] = ctk.StringVar()
        theme.entry(
            folder_wrap, textvariable=self._vars["models_dir"],
            placeholder_text=str(paths.default_models_dir()),
        ).grid(row=0, column=1, sticky="we")
        theme.secondary_button(folder_wrap, "Browse…", self._browse_models_dir, width=92, height=36).grid(
            row=0, column=2, padx=(8, 0),
        )
        ctk.CTkLabel(
            folder_wrap, text="A new folder takes effect after Save.",
            text_color=theme.MUTED, font=theme.font(12), anchor="w",
        ).grid(row=1, column=1, columnspan=2, sticky="w", pady=(4, 0))

        # Optional Cloud AI text enhancement card
        enh_body, lr = self._card_section(
            local,
            "Enhance Text with Cloud AI",
            lr,
            subtitle="Sends only the transcribed text (never audio) to fix English terms, numbers, and punctuation. Falls back to raw text on any error.",
            badge_text="Optional",
            badge_bg=theme.PASTEL_SKY,
            badge_fg=theme.INK,
        )
        er = self._switch(
            enh_body, "local_enhance_with_ai", "Enable Cloud AI text cleanup", 0,
            command=self._update_enhancer_widgets,
        )
        enh = ctk.CTkFrame(enh_body, fg_color="transparent")
        enh.grid(row=er, column=0, columnspan=3, sticky="we", pady=(4, 0))
        enh.grid_columnconfigure(1, weight=1)
        self._enhancer_panel = enh
        sub_r = 0
        self._vars["llm_provider"] = ctk.StringVar()
        sub_r = self._labelled(
            enh, "Provider",
            theme.option_menu(
                enh, values=list(PROVIDER_LABELS.values()), variable=self._vars["llm_provider"],
                command=lambda _v: self._on_llm_provider_changed(),
            ),
            sub_r,
        )
        self._vars["llm_model"] = ctk.StringVar()
        self._llm_model_box = theme.combobox(enh, values=[], variable=self._vars["llm_model"])
        sub_r = self._labelled(enh, "Model", self._llm_model_box, sub_r)
        self._vars["llm_base_url"] = ctk.StringVar()
        self._llm_base_url_entry = theme.entry(
            enh, textvariable=self._vars["llm_base_url"],
            placeholder_text="e.g. http://localhost:11434/v1",
        )
        sub_r = self._labelled(enh, "Base URL", self._llm_base_url_entry, sub_r)
        self._vars["llm_timeout_sec"] = ctk.StringVar()
        sub_r = self._labelled(enh, "Timeout (seconds)", theme.entry(enh, textvariable=self._vars["llm_timeout_sec"]), sub_r)
        self._llm_key_label = ctk.CTkLabel(enh, text="", font=theme.font(12, "bold"), anchor="w")
        self._llm_key_label.grid(row=sub_r, column=0, columnspan=3, sticky="w", pady=(6, 2))
        sub_r += 1
        self._llm_test_btn, self._llm_test_label = self._test_row(enh, sub_r, self._test_enhancer)

    def _build_mode_card(
        self,
        parent: ctk.CTkFrame,
        *,
        col: int,
        mode_id: str,
        bg: str,
        badge_text: str,
        title: str,
        desc: str,
        padx: tuple[int, int],
    ) -> dict[str, ctk.CTkBaseClass]:
        box = theme.card(parent, bg=bg, border_color=theme.CARD_BORDER, border_width=2, radius=16)
        box.grid(row=0, column=col, sticky="nsew", padx=padx)
        box.grid_columnconfigure(0, weight=1)

        top = ctk.CTkFrame(box, fg_color="transparent")
        top.grid(row=0, column=0, sticky="we", padx=16, pady=(11, 4))
        theme.badge(top, badge_text, bg=theme.INK, fg="#FFFFFF").pack(side="left")
        status_pill = ctk.CTkLabel(
            top, text="", text_color=theme.INK, font=theme.font(12, "bold"),
        )
        status_pill.pack(side="right")

        title_lbl = ctk.CTkLabel(
            box, text=title, text_color=theme.INK,
            font=theme.font(16, "bold"), anchor="w",
        )
        title_lbl.grid(row=1, column=0, sticky="w", padx=16, pady=(0, 1))

        desc_lbl = ctk.CTkLabel(
            box, text=desc, text_color="#32302C",
            font=theme.font(12), justify="left", wraplength=275, anchor="w",
        )
        desc_lbl.grid(row=2, column=0, sticky="w", padx=16, pady=(0, 8))

        action_btn = ctk.CTkButton(
            box, text="Select", width=116, height=32, corner_radius=9,
            fg_color=theme.CORAL, hover_color=theme.CORAL_HOVER,
            border_width=1, border_color=theme.CARD_BORDER,
            text_color="#FFFFFF", font=theme.font(12, "bold"),
            command=lambda m=mode_id: self._pick_mode(m),
        )
        action_btn.grid(row=3, column=0, sticky="w", padx=16, pady=(0, 11))

        for w in (box, top, title_lbl, desc_lbl, status_pill):
            w.bind("<Button-1>", lambda _e, m=mode_id: self._pick_mode(m))

        return {"box": box, "status": status_pill, "btn": action_btn}

    def _pick_mode(self, mode_id: str) -> None:
        self._vars["processing_mode"].set(mode_id)
        self._update_mode_panels()

    # --------------------------------------------------------- Dictation tab

    def _build_dictation(self, f: ctk.CTkScrollableFrame) -> None:
        r = 0
        hk_body, r = self._card_section(
            f,
            "Hotkey & Recording",
            r,
            subtitle="Pick your dictation trigger key or detect any keyboard key / mouse side button.",
            bg=theme.PASTEL_SKY_SOFT,
        )
        self._vars["hotkey"] = ctk.StringVar()
        key_row = ctk.CTkFrame(hk_body, fg_color="transparent")
        key_row.grid_columnconfigure(0, weight=1)
        self._hotkey_menu = theme.option_menu(
            key_row,
            values=[spec.label for spec in HOTKEYS.values()],
            variable=self._vars["hotkey"],
            command=self._on_hotkey_picked,
            dynamic_resizing=False,
        )
        self._hotkey_menu.grid(row=0, column=0, sticky="we")
        self._detect_btn = theme.primary_button(key_row, "Detect key…", self._detect_hotkey, width=124, height=36)
        self._detect_btn.grid(row=0, column=1, padx=(8, 0))

        hr = self._labelled(hk_body, "Dictation key", key_row, 0)
        self._hotkey_note = ctk.CTkLabel(
            hk_body, text="", text_color=theme.MUTED,
            font=theme.font(12), justify="left", wraplength=580, anchor="w",
        )
        self._hotkey_note.grid(row=hr, column=0, columnspan=3, sticky="w", pady=(0, 8))
        hr += 1
        self._vars["mode"] = ctk.StringVar()
        hr = self._labelled(
            hk_body, "Recording mode",
            theme.segmented(hk_body, values=list(MODE_LABELS.values()), variable=self._vars["mode"]), hr,
        )
        self._hint(hk_body, "You can also click the floating pill above the taskbar to start or stop.", hr)

        rec_body, r = self._card_section(
            f,
            "Recognition & Prompts",
            r,
            subtitle="Fine-tune Egyptian Arabic + English vocabulary and streaming chunk behavior.",
        )
        self._vars["language"] = ctk.StringVar()
        rr = self._labelled(
            rec_body, "Language",
            theme.segmented(rec_body, values=list(LANGUAGE_LABELS.values()), variable=self._vars["language"]), 0,
        )
        self._vars["custom_vocab"] = ctk.StringVar()
        rr = self._labelled(
            rec_body, "Names / terms",
            theme.entry(
                rec_body, textvariable=self._vars["custom_vocab"],
                placeholder_text="Comma separated, spelled exactly (e.g. Hossam, Masri Flow)",
            ),
            rr,
        )
        rr = self._switch(rec_body, "codeswitch_prompt", "Local models: hint English words (code-switching prompt)", rr)
        self._vars["initial_prompt"] = ctk.StringVar()
        rr = self._labelled(
            rec_body, "Local prompt",
            theme.entry(
                rec_body, textvariable=self._vars["initial_prompt"],
                placeholder_text="Optional: replaces the built-in prompt",
            ),
            rr,
        )
        self._switch(rec_body, "chunking_enabled", "Long recordings: process in parallel while I keep talking", rr)

        app_body, r = self._card_section(f, "App Preferences", r)
        ar = self._switch(app_body, "restore_clipboard", "Restore my clipboard after pasting", 0)
        ar = self._switch(app_body, "show_idle_pill", "Show the floating pill when idle", ar)
        ar = self._switch(app_body, "start_with_windows", "Start Masri Flow when I sign in to Windows", ar)
        ctk.CTkLabel(
            app_body,
            text="It opens quietly as the mic icon near the clock, ready for your dictation key.",
            text_color=theme.MUTED,
            font=theme.font(12),
            anchor="w",
        ).grid(row=ar, column=0, columnspan=3, sticky="w", padx=(4, 0))
        ar += 1
        ctk.CTkLabel(
            app_body,
            text=f"Settings & logs folder:  {paths.app_data_dir()}",
            text_color=theme.MUTED,
            font=theme.font(12),
            anchor="w",
        ).grid(row=ar, column=0, columnspan=3, sticky="w", pady=(8, 0))

    # ----------------------------------------------------------- API keys tab

    def _build_keys(self, f: ctk.CTkScrollableFrame) -> None:
        info = theme.card(f, bg=theme.PASTEL_YELLOW_SOFT, border_color=theme.CARD_BORDER, border_width=1, radius=14)
        info.grid(row=0, column=0, sticky="we", padx=6, pady=(4, 14))
        ctk.CTkLabel(
            info,
            text="Keys are saved directly in Windows Credential Manager — never in settings.json. "
                 "Environment variables (like GEMINI_API_KEY) are used automatically if no key is stored here.",
            text_color=theme.INK,
            font=theme.font(12),
            justify="left",
            wraplength=600,
            anchor="w",
        ).pack(fill="x", padx=16, pady=12)

        r = 1
        for provider, (label, _env) in secrets_store.PROVIDERS.items():
            is_google = provider == "google"
            box = theme.card(
                f,
                bg=theme.CARD_BG,
                border_color=theme.CARD_BORDER,
                border_width=1,
                radius=16,
            )
            box.grid(row=r, column=0, sticky="we", padx=6, pady=(0, 12))
            box.grid_columnconfigure(0, weight=1)

            header = ctk.CTkFrame(box, fg_color="transparent")
            header.grid(row=0, column=0, columnspan=3, sticky="we", padx=16, pady=(14, 4))
            ctk.CTkLabel(
                header, text=label, text_color=theme.INK, font=theme.font(15, "bold"),
            ).pack(side="left")
            if is_google:
                theme.badge(header, "Cloud mode", bg=theme.PASTEL_YELLOW, fg=theme.INK).pack(side="left", padx=10)
            status = ctk.CTkLabel(header, text="", font=theme.font(12, "bold"))
            status.pack(side="right")

            entry = theme.entry(box, show="•", placeholder_text="Paste a new key to save or replace it")
            entry.grid(row=1, column=0, sticky="we", padx=(16, 8), pady=(6, 14))
            theme.primary_button(
                box, "Save", lambda p=provider: self._save_key(p), width=78, height=36,
            ).grid(row=1, column=1, padx=(0, 6), pady=(6, 14))
            theme.secondary_button(
                box, "Remove", lambda p=provider: self._remove_key(p), width=86, height=36,
            ).grid(row=1, column=2, padx=(0, 16), pady=(6, 14))
            self._key_rows[provider] = {"status": status, "entry": entry}
            r += 1

    # ------------------------------------------------------------ form <-> data

    def _load_form(self, s: AppSettings) -> None:
        if self._win is None:
            return
        v = self._vars
        v["processing_mode"].set(s.processing_mode if s.processing_mode in ("cloud", "local") else "cloud")
        v["cloud_model"].set(s.cloud_model)
        v["upload_codec"].set(CODEC_LABELS.get(s.upload_codec, "Auto"))
        v["device"].set(DEVICE_LABELS.get(s.device, DEVICE_LABELS["cuda"]))
        v["model_id"].set(s.model_id)
        v["models_dir"].set(s.models_dir)
        v["llm_provider"].set(PROVIDER_LABELS.get(s.llm_provider, PROVIDER_LABELS["google"]))
        v["llm_model"].set(s.llm_model)
        v["llm_base_url"].set(s.llm_base_url)
        v["llm_timeout_sec"].set(f"{s.llm_timeout_sec:g}")
        self._set_hotkey(s.hotkey)
        v["mode"].set(MODE_LABELS.get(s.mode, MODE_LABELS["hold"]))
        v["language"].set(LANGUAGE_LABELS.get(s.language, LANGUAGE_LABELS["auto"]))
        v["custom_vocab"].set(s.custom_vocab)
        v["initial_prompt"].set(s.initial_prompt)
        for key in ("local_enhance_with_ai", "codeswitch_prompt", "chunking_enabled", "restore_clipboard",
                    "show_idle_pill", "start_with_windows"):
            v[key].set(bool(getattr(s, key)))
        self._update_mode_panels()
        self._update_enhancer_widgets()
        self._refresh_key_status()
        if self._model_view is not None:
            self._model_view.refresh()
        self._status.configure(text="")

    def _collect(self) -> AppSettings:
        """Build a new settings object from the form. Raises ValueError on bad input."""
        v = self._vars
        d = dataclasses.replace(self._live)
        mode_val = v["processing_mode"].get()
        d.processing_mode = mode_val if mode_val in ("cloud", "local") else "cloud"
        d.cloud_model = v["cloud_model"].get().strip()
        d.upload_codec = _invert(CODEC_LABELS).get(v["upload_codec"].get(), "auto")
        d.device = _invert(DEVICE_LABELS).get(v["device"].get(), "cuda")
        d.model_id = v["model_id"].get() if v["model_id"].get() in MODELS else d.model_id
        d.models_dir = v["models_dir"].get().strip()
        d.local_enhance_with_ai = bool(v["local_enhance_with_ai"].get())
        d.llm_provider = _invert(PROVIDER_LABELS).get(v["llm_provider"].get(), "google")
        d.llm_model = v["llm_model"].get().strip()
        d.llm_base_url = v["llm_base_url"].get().strip()
        d.hotkey = self._hotkey_id or d.hotkey
        d.mode = _invert(MODE_LABELS).get(v["mode"].get(), "hold")
        d.language = _invert(LANGUAGE_LABELS).get(v["language"].get(), "auto")
        d.custom_vocab = v["custom_vocab"].get().strip()
        d.initial_prompt = v["initial_prompt"].get().strip()
        for key in ("codeswitch_prompt", "chunking_enabled", "restore_clipboard", "show_idle_pill",
                    "start_with_windows"):
            setattr(d, key, bool(v[key].get()))

        if not d.cloud_model:
            raise ValueError("Choose a Gemini model")
        try:
            timeout = float(v["llm_timeout_sec"].get())
        except ValueError:
            raise ValueError("Timeout must be a number of seconds") from None
        if not 1.0 <= timeout <= 60.0:
            raise ValueError("Timeout must be between 1 and 60 seconds")
        d.llm_timeout_sec = timeout
        if d.local_enhance_with_ai and not d.llm_model:
            raise ValueError("Choose a model for text enhancement")
        if d.local_enhance_with_ai and d.llm_provider == "openai-compatible" and not d.llm_base_url:
            raise ValueError("The custom provider needs a Base URL")
        return d

    def _save(self) -> None:
        try:
            draft = self._collect()
        except ValueError as exc:
            self._status.configure(text=str(exc), text_color=theme.ERR)
            return
        try:
            self._on_save(draft)
        except Exception as exc:
            logger.exception("Applying settings failed")
            self._status.configure(text=f"Could not apply: {exc}", text_color=theme.ERR)
            return
        self._status.configure(text="Saved ✓", text_color=theme.OK)

    # ---------------------------------------------------------------- hotkey

    def _set_hotkey(self, hotkey_id: str) -> None:
        spec = resolve_hotkey(hotkey_id)
        self._hotkey_id = spec.id
        labels = [s.label for s in HOTKEYS.values()]
        if spec.id not in HOTKEYS:  # a detected custom key
            labels.append(spec.label)
        self._hotkey_menu.configure(values=labels)
        self._vars["hotkey"].set(spec.label)
        if spec.is_modifier:
            note = (f"Hold {spec.label} for a moment to start. Shortcuts that use it (like {spec.label.split()[-1]}+C) "
                    "are ignored, so they keep working normally.")
        elif spec.mouse_button:
            note = "The button stops doing Back / Forward in apps while it is your dictation key."
        else:
            note = f"{spec.label} stops doing its usual job while it is your dictation key."
        self._hotkey_note.configure(text=note, text_color=theme.MUTED)

    def _on_hotkey_picked(self, label: str) -> None:
        for spec in HOTKEYS.values():
            if spec.label == label:
                self._set_hotkey(spec.id)
                return

    def _detect_hotkey(self) -> None:
        if self._on_capture_hotkey is None:
            return
        self._detect_btn.configure(text="Press a key…", state="disabled")
        self._hotkey_note.configure(
            text="Press the key or mouse side button you want to use (Esc to cancel).",
            text_color=theme.WARN,
        )

        def done(hotkey_id: str | None, message: str) -> None:
            def show() -> None:
                if self._win is None:
                    return
                self._detect_btn.configure(text="Detect key…", state="normal")
                if hotkey_id:
                    self._set_hotkey(hotkey_id)
                    self._status.configure(
                        text=f"Dictation key: {message} — press Save to keep it",
                        text_color=theme.OK,
                    )
                else:
                    self._set_hotkey(self._hotkey_id)
                    if message:
                        self._hotkey_note.configure(text=message, text_color=theme.ERR)

            self._host.post(show)

        self._on_capture_hotkey(done)

    # ---------------------------------------------------------- dynamic parts

    def _update_mode_panels(self) -> None:
        local = self._vars["processing_mode"].get() == "local"
        (self._local_panel if local else self._cloud_panel).grid()
        (self._cloud_panel if local else self._local_panel).grid_remove()

        # Update visual state of the two pastel mode cards
        for mode_id, card_refs in (("cloud", self._cloud_card), ("local", self._local_card)):
            selected = (mode_id == "local") == local
            card_refs["box"].configure(
                border_width=2 if selected else 1,
                border_color=theme.INK if selected else "#8A857C",
            )
            card_refs["status"].configure(text="Active ✓" if selected else "")
            card_refs["btn"].configure(
                text="Selected ✓" if selected else "Use this mode",
                fg_color=theme.INK if selected else theme.CORAL,
                hover_color=theme.INK_HOVER if selected else theme.CORAL_HOVER,
            )

    def _update_enhancer_widgets(self) -> None:
        if self._vars["local_enhance_with_ai"].get():
            self._enhancer_panel.grid()
        else:
            self._enhancer_panel.grid_remove()
        provider = _invert(PROVIDER_LABELS).get(self._vars["llm_provider"].get(), "google")
        self._llm_model_box.configure(values=LLM_MODELS_BY_PROVIDER.get(provider, []))
        is_custom = provider == "openai-compatible"
        self._llm_base_url_entry.configure(
            state="normal" if is_custom else "disabled",
            fg_color=theme.INPUT_BG if is_custom else theme.INPUT_DISABLED_BG,
        )
        self._refresh_key_status()

    def _on_llm_provider_changed(self) -> None:
        provider = _invert(PROVIDER_LABELS).get(self._vars["llm_provider"].get(), "google")
        models = LLM_MODELS_BY_PROVIDER.get(provider, [])
        if self._vars["llm_model"].get() not in models:
            self._vars["llm_model"].set(models[0] if models else "")
        self._update_enhancer_widgets()

    @staticmethod
    def _key_text(provider: str, *, dark: bool = False) -> tuple[str, str]:
        source = secrets_store.key_source(provider)
        ok_c = theme.OK_BRIGHT if dark else theme.OK
        warn_c = theme.WARN_BRIGHT if dark else theme.WARN
        muted_c = theme.DARK_CARD_MUTED if dark else theme.MUTED
        if source == "stored":
            return "Key saved ✓", ok_c
        if source == "env":
            return f"Using {secrets_store.env_source_name(provider)} ✓", ok_c
        if provider == "openai-compatible":
            return "No key (fine for local servers)", muted_c
        return "No key yet", warn_c

    def _refresh_key_status(self) -> None:
        if self._win is None:
            return
        for provider, row in self._key_rows.items():
            text, color = self._key_text(provider)
            row["status"].configure(text=text, text_color=color)
        text, color = self._key_text("google", dark=True)
        self._cloud_key_label.configure(text=text, text_color=color)
        provider = _invert(PROVIDER_LABELS).get(self._vars["llm_provider"].get(), "google")
        text, color = self._key_text(provider)
        self._llm_key_label.configure(text=f"{PROVIDER_LABELS[provider]} key: {text}", text_color=color)

    def _save_key(self, provider: str) -> None:
        entry = self._key_rows[provider]["entry"]
        value = entry.get().strip()
        if not value:
            self._status.configure(text="Paste a key first", text_color=theme.WARN)
            return
        try:
            secrets_store.set_key(provider, value)
        except secrets_store.SecretStoreError as exc:
            self._status.configure(text=str(exc), text_color=theme.ERR)
            return
        entry.delete(0, "end")
        self._status.configure(text=f"{PROVIDER_LABELS[provider]} key saved ✓", text_color=theme.OK)
        self._refresh_key_status()
        self._on_keys_changed()

    def _remove_key(self, provider: str) -> None:
        try:
            secrets_store.delete_key(provider)
        except secrets_store.SecretStoreError as exc:
            self._status.configure(text=str(exc), text_color=theme.ERR)
            return
        self._status.configure(text=f"{PROVIDER_LABELS[provider]} key removed", text_color=theme.MUTED)
        self._refresh_key_status()
        self._on_keys_changed()

    def _browse_models_dir(self) -> None:
        current = self._vars["models_dir"].get().strip() or str(paths.default_models_dir())
        chosen = filedialog.askdirectory(parent=self._win, initialdir=current, title="Models folder")
        if chosen:
            self._vars["models_dir"].set(str(Path(chosen)))

    # ---------------------------------------------------------------- testing

    def _run_test(
        self,
        kind: str,
        button: ctk.CTkButton,
        label: ctk.CTkLabel,
        fn: TestCallback,
        *,
        dark: bool = False,
    ) -> None:
        ok_c = theme.OK_BRIGHT if dark else theme.OK
        err_c = theme.ERR_BRIGHT if dark else theme.ERR
        muted_c = theme.DARK_CARD_MUTED if dark else theme.MUTED
        try:
            draft = self._collect()
        except ValueError as exc:
            label.configure(text=str(exc), text_color=err_c)
            return
        button.configure(state="disabled")
        label.configure(text="Testing…", text_color=muted_c)

        def work() -> None:
            try:
                ok, message = fn(draft)
            except Exception as exc:
                ok, message = False, str(exc)

            def show() -> None:
                if self._win is None:
                    return
                button.configure(state="normal")
                label.configure(text=message[:300], text_color=ok_c if ok else err_c)

            self._host.post(show)

        threading.Thread(target=work, name=f"test-{kind}", daemon=True).start()

    def _test_cloud(self) -> None:
        self._run_test("cloud", self._cloud_test_btn, self._cloud_test_label, self._on_test_cloud, dark=True)

    def _test_enhancer(self) -> None:
        self._run_test("enhancer", self._llm_test_btn, self._llm_test_label, self._on_test_enhancer)
