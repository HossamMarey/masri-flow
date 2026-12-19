"""First-run welcome: pick Cloud (paste a Gemini key) or Local (download a model)."""

from __future__ import annotations

import threading
import webbrowser
from typing import Callable

import customtkinter as ctk

from masri_flow import paths
from masri_flow.config import DEFAULT_MODEL_ID, MODELS
from masri_flow.ui import theme
from masri_flow.ui.host import UiHost

GEMINI_KEY_URL = "https://aistudio.google.com/apikey"


class OnboardingWindow:
    def __init__(
        self,
        host: UiHost,
        on_cloud_key: Callable[[str], tuple[bool, str]],
        on_choose_local: Callable[[], None],
    ) -> None:
        """``on_cloud_key`` saves + checks the key (runs on a worker thread)."""
        self._host = host
        self._on_cloud_key = on_cloud_key
        self._on_choose_local = on_choose_local
        self._win: ctk.CTkToplevel | None = None

    def open(self) -> None:
        self._host.post(self._build)

    def _build(self) -> None:
        if self._win is not None and self._win.winfo_exists():
            self._win.lift()
            return
        root = self._host.root
        assert root is not None
        win = ctk.CTkToplevel(root)
        win.title(f"Welcome to {paths.APP_DISPLAY_NAME}")
        win.geometry("880x590")
        win.resizable(False, False)
        win.configure(fg_color=theme.SIDEBAR_BG)
        win.protocol("WM_DELETE_WINDOW", self._close)
        theme.set_window_icon(win)
        win.after(250, win.lift)
        win.after(300, win.focus_force)
        self._win = win

        # Warm off-white rounded canvas framed by dark charcoal shell
        canvas = ctk.CTkFrame(win, fg_color=theme.CANVAS_BG, corner_radius=20)
        canvas.pack(fill="both", expand=True, padx=12, pady=12)

        # Header
        top = ctk.CTkFrame(canvas, fg_color="transparent")
        top.pack(fill="x", padx=28, pady=(22, 6))
        self._brand_icon = theme.icon("brand", size=36)
        ctk.CTkLabel(top, text="", image=self._brand_icon).pack(side="left", padx=(0, 12))
        title_wrap = ctk.CTkFrame(top, fg_color="transparent")
        title_wrap.pack(side="left")
        t_row = ctk.CTkFrame(title_wrap, fg_color="transparent")
        t_row.pack(anchor="w")
        ctk.CTkLabel(
            t_row, text="Welcome to ", text_color=theme.MUTED,
            font=theme.font(22, "bold"),
        ).pack(side="left")
        ctk.CTkLabel(
            t_row, text="Masri", text_color=theme.INK,
            font=theme.font(22, "bold"),
        ).pack(side="left")
        ctk.CTkLabel(
            t_row, text=" Flow", text_color=theme.CORAL,
            font=theme.font(22, "bold"),
        ).pack(side="left")
        ctk.CTkLabel(
            title_wrap,
            text="Egyptian Arabic voice typing in any app. How should your speech be processed?",
            text_color=theme.MUTED,
            font=theme.font(13),
            anchor="w",
        ).pack(anchor="w")

        # Two signature pastel cards side by side
        cards = ctk.CTkFrame(canvas, fg_color="transparent")
        cards.pack(fill="both", expand=True, padx=26, pady=(12, 8))
        cards.grid_columnconfigure((0, 1), weight=1, uniform="c")
        cards.grid_rowconfigure(0, weight=1)

        # ---- Cloud Card (Butter Yellow) ----
        cloud = theme.card(cards, bg=theme.PASTEL_YELLOW, border_color=theme.CARD_BORDER, border_width=2, radius=18)
        cloud.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        theme.badge(cloud, "Recommended", bg=theme.INK, fg="#FFFFFF").pack(anchor="w", padx=20, pady=(18, 8))
        ctk.CTkLabel(
            cloud, text="Cloud (Gemini)", text_color=theme.INK,
            font=theme.font(19, "bold"), anchor="w",
        ).pack(anchor="w", padx=20, pady=(0, 6))
        ctk.CTkLabel(
            cloud, justify="left", wraplength=340, anchor="w",
            text_color="#2D2B27", font=theme.font(13),
            text="• Best accuracy for Egyptian + English\n"
                 "• Clean text: English terms, digits, punctuation\n"
                 "• Tiny app, nothing to download\n"
                 "• Needs internet & a free Gemini API key",
        ).pack(anchor="w", padx=20)

        theme.secondary_button(
            cloud, "1. Get a free Gemini key ↗",
            lambda: webbrowser.open(GEMINI_KEY_URL), width=210, height=34,
        ).pack(anchor="w", padx=20, pady=(14, 8))

        self._key_entry = theme.entry(cloud, show="•", placeholder_text="2. Paste your Gemini key here", width=340)
        self._key_entry.pack(anchor="w", padx=20)

        self._cloud_btn = theme.primary_button(
            cloud, "3. Save key and start", self._submit_key, width=190, height=38,
        )
        self._cloud_btn.pack(anchor="w", padx=20, pady=(10, 6))

        self._cloud_status = ctk.CTkLabel(
            cloud, text="", text_color=theme.INK,
            font=theme.font(12, "bold"), wraplength=340, justify="left", anchor="w",
        )
        self._cloud_status.pack(anchor="w", padx=20, pady=(0, 12))

        # ---- Local Card (Soft Lavender) ----
        local = theme.card(cards, bg=theme.PASTEL_LAVENDER, border_color=theme.CARD_BORDER, border_width=2, radius=18)
        local.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        theme.badge(local, "Offline & Private", bg=theme.INK, fg="#FFFFFF").pack(anchor="w", padx=20, pady=(18, 8))
        size = MODELS[DEFAULT_MODEL_ID].size_mb
        ctk.CTkLabel(
            local, text="Local (on this PC)", text_color=theme.INK,
            font=theme.font(19, "bold"), anchor="w",
        ).pack(anchor="w", padx=20, pady=(0, 6))
        ctk.CTkLabel(
            local, justify="left", wraplength=340, anchor="w",
            text_color="#2D2B27", font=theme.font(13),
            text=f"• Your voice never leaves this PC\n"
                 f"• Works completely without internet\n"
                 f"• One-time model download (from {MODELS['small-egy'].size_mb} MB; recommended {size} MB)\n"
                 f"• Fast with an NVIDIA GPU, slower on CPU\n"
                 f"• Optional: send only text to AI for cleanup",
        ).pack(anchor="w", padx=20)

        theme.dark_button(
            local, "Use Local mode", self._choose_local, width=180, height=38,
        ).pack(anchor="w", padx=20, pady=(24, 16))

        ctk.CTkLabel(
            canvas,
            text="You can switch modes any time from Settings or the tray icon.",
            text_color=theme.MUTED,
            font=theme.font(12),
        ).pack(pady=(6, 14))

    def _close(self) -> None:
        if self._win is not None:
            self._win.destroy()
        self._win = None

    def _submit_key(self) -> None:
        key = self._key_entry.get().strip()
        if not key:
            self._cloud_status.configure(text="Paste your Gemini API key first.", text_color=theme.ERR)
            return
        self._cloud_btn.configure(state="disabled")
        self._cloud_status.configure(text="Checking the key…", text_color=theme.INK)

        def work() -> None:
            try:
                ok, message = self._on_cloud_key(key)
            except Exception as exc:
                ok, message = False, str(exc)

            def show() -> None:
                if self._win is None:
                    return
                self._cloud_btn.configure(state="normal")
                self._cloud_status.configure(text=message, text_color=theme.OK if ok else theme.ERR)
                if ok:
                    self._win.after(1200, self._close)

            self._host.post(show)

        threading.Thread(target=work, name="onboarding-key", daemon=True).start()

    def _choose_local(self) -> None:
        self._close()
        self._on_choose_local()
