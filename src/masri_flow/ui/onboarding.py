"""First-run welcome: pick Cloud (paste a Gemini key) or Local (download a model)."""

from __future__ import annotations

import threading
import webbrowser
from typing import Callable

import customtkinter as ctk

from masri_flow import paths
from masri_flow.config import MODELS, DEFAULT_MODEL_ID
from masri_flow.ui.host import UiHost

GEMINI_KEY_URL = "https://aistudio.google.com/apikey"
OK = "#22C55E"
ERR = "#F43F5E"
MUTED = "#9AA4B8"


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
        win.geometry("820x470")
        win.resizable(False, False)
        win.protocol("WM_DELETE_WINDOW", self._close)
        win.after(250, win.lift)
        win.after(300, win.focus_force)
        self._win = win

        ctk.CTkLabel(win, text=f"Welcome to {paths.APP_DISPLAY_NAME}",
                     font=ctk.CTkFont(size=22, weight="bold")).pack(pady=(20, 2))
        ctk.CTkLabel(win, text="Egyptian Arabic voice typing in any app. How should your speech be processed?",
                     text_color=MUTED).pack(pady=(0, 14))

        cards = ctk.CTkFrame(win, fg_color="transparent")
        cards.pack(fill="both", expand=True, padx=20)
        cards.grid_columnconfigure((0, 1), weight=1, uniform="c")

        cloud = ctk.CTkFrame(cards, border_width=2, border_color=("#3B8ED0", "#1F6AA5"))
        cloud.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        ctk.CTkLabel(cloud, text="☁  Cloud — Recommended", font=ctk.CTkFont(size=16, weight="bold")).pack(
            anchor="w", padx=16, pady=(14, 4))
        ctk.CTkLabel(
            cloud, justify="left", wraplength=340, anchor="w",
            text="• Best accuracy for Egyptian + English\n• Clean text: English terms, numbers, punctuation\n"
                 "• Tiny app, nothing to download\n• Needs internet and a free Gemini API key",
        ).pack(anchor="w", padx=16)
        ctk.CTkButton(cloud, text="1. Get a free Gemini key ↗", fg_color="gray30",
                      command=lambda: webbrowser.open(GEMINI_KEY_URL)).pack(anchor="w", padx=16, pady=(12, 6))
        self._key_entry = ctk.CTkEntry(cloud, show="•", placeholder_text="2. Paste the key here", width=320)
        self._key_entry.pack(anchor="w", padx=16)
        self._cloud_btn = ctk.CTkButton(cloud, text="3. Save key and start", command=self._submit_key)
        self._cloud_btn.pack(anchor="w", padx=16, pady=8)
        self._cloud_status = ctk.CTkLabel(cloud, text="", wraplength=340, justify="left")
        self._cloud_status.pack(anchor="w", padx=16, pady=(0, 10))

        local = ctk.CTkFrame(cards)
        local.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        size = MODELS[DEFAULT_MODEL_ID].size_mb
        ctk.CTkLabel(local, text="💻  Local (offline)", font=ctk.CTkFont(size=16, weight="bold")).pack(
            anchor="w", padx=16, pady=(14, 4))
        ctk.CTkLabel(
            local, justify="left", wraplength=340, anchor="w",
            text=f"• Your voice never leaves this PC\n• Works without internet\n"
                 f"• One-time model download (from {MODELS['small-egy'].size_mb} MB; recommended {size} MB)\n"
                 "• Fast with an NVIDIA GPU, slower on CPU\n• Optional: send only the text to AI for cleanup",
        ).pack(anchor="w", padx=16)
        ctk.CTkButton(local, text="Use Local mode", fg_color="gray30", command=self._choose_local).pack(
            anchor="w", padx=16, pady=14)

        ctk.CTkLabel(win, text="You can switch any time from Settings or the tray icon.", text_color=MUTED).pack(
            pady=(8, 14))

    def _close(self) -> None:
        if self._win is not None:
            self._win.destroy()
        self._win = None

    def _submit_key(self) -> None:
        key = self._key_entry.get().strip()
        if not key:
            self._cloud_status.configure(text="Paste your Gemini API key first.", text_color=ERR)
            return
        self._cloud_btn.configure(state="disabled")
        self._cloud_status.configure(text="Checking the key…", text_color=MUTED)

        def work() -> None:
            try:
                ok, message = self._on_cloud_key(key)
            except Exception as exc:
                ok, message = False, str(exc)

            def show() -> None:
                if self._win is None:
                    return
                self._cloud_btn.configure(state="normal")
                self._cloud_status.configure(text=message, text_color=OK if ok else ERR)
                if ok:
                    self._win.after(1200, self._close)

            self._host.post(show)

        threading.Thread(target=work, name="onboarding-key", daemon=True).start()

    def _choose_local(self) -> None:
        self._close()
        self._on_choose_local()
