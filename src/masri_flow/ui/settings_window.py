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
    hotkey_label,
)
from masri_flow.hotkeys import resolve as resolve_hotkey
from masri_flow.local.model_manager import ModelManager
from masri_flow.local.runtime_pack import GpuRuntimePack
from masri_flow.ui.host import UiHost
from masri_flow.ui.model_manager_view import GpuRuntimeView, ModelManagerView

logger = logging.getLogger(__name__)

TestCallback = Callable[[AppSettings], tuple[bool, str]]

GEMINI_KEY_URL = "https://aistudio.google.com/apikey"
TABS = ("Mode", "Dictation", "API keys")

PROCESSING_LABELS = {"cloud": "☁  Cloud (Gemini) — recommended", "local": "💻  Local (offline)"}
MODE_LABELS = {"hold": "Hold to talk", "toggle": "Press to start / stop"}
LANGUAGE_LABELS = {"auto": "Auto (Arabic + English)", "ar": "Arabic only"}
DEVICE_LABELS = {"cuda": "GPU (CUDA)", "cpu": "CPU"}
CODEC_LABELS = {"auto": "Auto", "opus": "Opus", "mp3": "MP3"}
PROVIDER_LABELS = {p: label for p, (label, _) in secrets_store.PROVIDERS.items()}

OK_COLOR = "#22C55E"
WARN_COLOR = "#F59E0B"
ERR_COLOR = "#F43F5E"
MUTED_COLOR = "#9AA4B8"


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
            self._tabs.set(tab)

    def _build(self) -> None:
        root = self._host.root
        assert root is not None
        win = ctk.CTkToplevel(root)
        win.title(f"{paths.APP_DISPLAY_NAME} — Settings")
        win.geometry("760x700")
        win.minsize(660, 540)
        win.protocol("WM_DELETE_WINDOW", self._close)
        self._win = win
        self._vars = {}
        self._key_rows = {}

        tabs = ctk.CTkTabview(win)
        tabs.pack(fill="both", expand=True, padx=12, pady=(8, 0))
        self._tabs = tabs
        for name in TABS:
            tabs.add(name)
        self._build_mode(self._scroll(tabs.tab("Mode")))
        self._build_dictation(self._scroll(tabs.tab("Dictation")))
        self._build_keys(self._scroll(tabs.tab("API keys")))

        footer = ctk.CTkFrame(win, fg_color="transparent")
        footer.pack(fill="x", padx=12, pady=10)
        ctk.CTkLabel(footer, text=f"v{paths.APP_VERSION}", text_color=MUTED_COLOR).pack(side="left")
        self._status = ctk.CTkLabel(footer, text="", text_color=MUTED_COLOR)
        self._status.pack(side="left", padx=12)
        ctk.CTkButton(footer, text="Close", width=90, fg_color="gray30", command=self._close).pack(side="right")
        ctk.CTkButton(footer, text="Save", width=110, command=self._save).pack(side="right", padx=8)

    def _close(self) -> None:
        if self._on_cancel_capture is not None:
            self._on_cancel_capture()
        if self._win is not None:
            self._win.destroy()
        self._win = None
        self._model_view = None

    # ----------------------------------------------------------- small helpers

    @staticmethod
    def _scroll(tab: ctk.CTkFrame) -> ctk.CTkScrollableFrame:
        frame = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        frame.pack(fill="both", expand=True)
        frame.grid_columnconfigure(1, weight=1)
        return frame

    @staticmethod
    def _section(parent: ctk.CTkFrame, title: str, row: int) -> int:
        ctk.CTkLabel(parent, text=title, font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(14, 4))
        return row + 1

    @staticmethod
    def _hint(parent: ctk.CTkFrame, text: str, row: int) -> int:
        ctk.CTkLabel(parent, text=text, text_color=MUTED_COLOR, justify="left", wraplength=640, anchor="w").grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(0, 4))
        return row + 1

    def _switch(self, parent: ctk.CTkFrame, key: str, text: str, row: int,
                command: Callable[[], None] | None = None) -> int:
        var = ctk.BooleanVar()
        self._vars[key] = var
        ctk.CTkSwitch(parent, text=text, variable=var, onvalue=True, offvalue=False, command=command).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=4)
        return row + 1

    @staticmethod
    def _labelled(parent: ctk.CTkFrame, label: str, widget: ctk.CTkBaseClass, row: int) -> int:
        ctk.CTkLabel(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
        widget.grid(row=row, column=1, columnspan=2, sticky="we", pady=4)
        return row + 1

    def _test_row(self, parent: ctk.CTkFrame, row: int, command: Callable[[], None]) -> tuple[ctk.CTkButton, ctk.CTkLabel]:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=row, column=0, columnspan=3, sticky="we", pady=4)
        button = ctk.CTkButton(frame, text="Test connection", width=140, command=command)
        button.pack(side="left")
        label = ctk.CTkLabel(frame, text="", wraplength=480, justify="left")
        label.pack(side="left", padx=10)
        return button, label

    # -------------------------------------------------------------- Mode tab

    def _build_mode(self, f: ctk.CTkScrollableFrame) -> None:
        r = self._section(f, "Processing mode", 0)
        self._vars["processing_mode"] = ctk.StringVar()
        ctk.CTkSegmentedButton(
            f, values=list(PROCESSING_LABELS.values()), variable=self._vars["processing_mode"],
            command=lambda _v: self._update_mode_panels(),
        ).grid(row=r, column=0, columnspan=3, sticky="w", pady=4)
        r += 1

        # --- Cloud panel ---
        cloud = ctk.CTkFrame(f, fg_color="transparent")
        cloud.grid(row=r, column=0, columnspan=3, sticky="we")
        cloud.grid_columnconfigure(1, weight=1)
        self._cloud_panel = cloud
        cr = self._hint(
            cloud,
            "Your voice is sent to Google Gemini, which transcribes it and cleans it up in one step "
            "(English words in English, numbers as digits, punctuation, no stutters). Before upload, "
            "silences are cut out and the audio is compressed, so you pay only for the seconds you speak.",
            0,
        )
        self._vars["cloud_model"] = ctk.StringVar()
        cr = self._labelled(cloud, "Gemini model",
                            ctk.CTkComboBox(cloud, values=GEMINI_AUDIO_MODELS, variable=self._vars["cloud_model"]), cr)
        self._vars["upload_codec"] = ctk.StringVar()
        cr = self._labelled(cloud, "Upload format",
                            ctk.CTkSegmentedButton(cloud, values=list(CODEC_LABELS.values()),
                                                   variable=self._vars["upload_codec"]), cr)
        cr = self._hint(cloud, "Auto sends Opus (smallest) and switches to MP3 by itself if Gemini refuses it.", cr)
        key_row = ctk.CTkFrame(cloud, fg_color="transparent")
        key_row.grid(row=cr, column=0, columnspan=3, sticky="we", pady=4)
        self._cloud_key_label = ctk.CTkLabel(key_row, text="", anchor="w")
        self._cloud_key_label.pack(side="left")
        ctk.CTkButton(key_row, text="Get a free key", width=120, fg_color="gray30",
                      command=lambda: webbrowser.open(GEMINI_KEY_URL)).pack(side="right")
        ctk.CTkButton(key_row, text="Add key", width=90,
                      command=lambda: self._tabs.set("API keys")).pack(side="right", padx=6)
        cr += 1
        self._cloud_test_btn, self._cloud_test_label = self._test_row(cloud, cr, self._test_cloud)

        # --- Local panel ---
        local = ctk.CTkFrame(f, fg_color="transparent")
        local.grid(row=r, column=0, columnspan=3, sticky="we")
        local.grid_columnconfigure(1, weight=1)
        self._local_panel = local
        lr = self._hint(local, "Audio never leaves your PC. Download a model once, then it works offline.", 0)
        self._vars["device"] = ctk.StringVar()
        self._device_button = ctk.CTkSegmentedButton(local, values=list(DEVICE_LABELS.values()),
                                                     variable=self._vars["device"])
        lr = self._labelled(local, "Run on", self._device_button, lr)
        if self._gpu_present():
            GpuRuntimeView(local, self._host, self._gpu_pack).grid(row=lr, column=0, columnspan=3, sticky="we", pady=4)
            lr += 1
        else:
            lr = self._hint(local, "No NVIDIA GPU detected: local models will run on the CPU.", lr)

        lr = self._section(local, "Local models", lr)
        self._vars["model_id"] = ctk.StringVar()
        self._model_view = ModelManagerView(local, self._host, self._models, self._vars["model_id"],
                                            self._active_local_model)
        self._model_view.grid(row=lr, column=0, columnspan=3, sticky="we")
        lr += 1
        lr = self._section(local, "Models folder", lr)
        self._vars["models_dir"] = ctk.StringVar()
        folder_row = ctk.CTkFrame(local, fg_color="transparent")
        folder_row.grid(row=lr, column=0, columnspan=3, sticky="we")
        folder_row.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(folder_row, textvariable=self._vars["models_dir"],
                     placeholder_text=str(paths.default_models_dir())).grid(row=0, column=0, sticky="we")
        ctk.CTkButton(folder_row, text="Browse…", width=90, command=self._browse_models_dir).grid(
            row=0, column=1, padx=(8, 0))
        lr += 1
        lr = self._hint(local, "A new folder takes effect after Save.", lr)

        lr = self._section(local, "Enhance text with Cloud AI (optional)", lr)
        lr = self._hint(local, "Sends only the transcribed text (never audio) to an AI model that fixes English "
                               "terms, numbers and punctuation. Falls back to the raw text on any error.", lr)
        lr = self._switch(local, "local_enhance_with_ai", "Enhance text with Cloud AI", lr,
                          command=self._update_enhancer_widgets)
        enh = ctk.CTkFrame(local, fg_color="transparent")
        enh.grid(row=lr, column=0, columnspan=3, sticky="we")
        enh.grid_columnconfigure(1, weight=1)
        self._enhancer_panel = enh
        er = 0
        self._vars["llm_provider"] = ctk.StringVar()
        er = self._labelled(enh, "Provider", ctk.CTkOptionMenu(
            enh, values=list(PROVIDER_LABELS.values()), variable=self._vars["llm_provider"],
            command=lambda _v: self._on_llm_provider_changed()), er)
        self._vars["llm_model"] = ctk.StringVar()
        self._llm_model_box = ctk.CTkComboBox(enh, values=[], variable=self._vars["llm_model"])
        er = self._labelled(enh, "Model", self._llm_model_box, er)
        self._vars["llm_base_url"] = ctk.StringVar()
        self._llm_base_url_entry = ctk.CTkEntry(enh, textvariable=self._vars["llm_base_url"],
                                                placeholder_text="e.g. http://localhost:11434/v1")
        er = self._labelled(enh, "Base URL", self._llm_base_url_entry, er)
        self._vars["llm_timeout_sec"] = ctk.StringVar()
        er = self._labelled(enh, "Timeout (seconds)", ctk.CTkEntry(enh, textvariable=self._vars["llm_timeout_sec"]), er)
        self._llm_key_label = ctk.CTkLabel(enh, text="", anchor="w")
        self._llm_key_label.grid(row=er, column=0, columnspan=3, sticky="w", pady=4)
        er += 1
        self._llm_test_btn, self._llm_test_label = self._test_row(enh, er, self._test_enhancer)

    # --------------------------------------------------------- Dictation tab

    def _build_dictation(self, f: ctk.CTkScrollableFrame) -> None:
        r = self._section(f, "Hotkey", 0)
        self._vars["hotkey"] = ctk.StringVar()
        key_row = ctk.CTkFrame(f, fg_color="transparent")
        key_row.grid_columnconfigure(0, weight=1)
        self._hotkey_menu = ctk.CTkOptionMenu(
            key_row, values=[spec.label for spec in HOTKEYS.values()], variable=self._vars["hotkey"],
            command=self._on_hotkey_picked, dynamic_resizing=False,
        )
        self._hotkey_menu.grid(row=0, column=0, sticky="we")
        self._detect_btn = ctk.CTkButton(key_row, text="Detect key…", width=120, command=self._detect_hotkey)
        self._detect_btn.grid(row=0, column=1, padx=(8, 0))
        r = self._labelled(f, "Dictation key", key_row, r)
        self._hotkey_note = ctk.CTkLabel(f, text="", text_color=MUTED_COLOR, justify="left", wraplength=640, anchor="w")
        self._hotkey_note.grid(row=r, column=0, columnspan=3, sticky="w", pady=(0, 4))
        r += 1
        self._vars["mode"] = ctk.StringVar()
        r = self._labelled(f, "Recording mode",
                           ctk.CTkSegmentedButton(f, values=list(MODE_LABELS.values()), variable=self._vars["mode"]), r)
        r = self._hint(f, "You can also click the small floating pill above the taskbar to start / stop.", r)

        r = self._section(f, "Recognition", r)
        self._vars["language"] = ctk.StringVar()
        r = self._labelled(f, "Language", ctk.CTkSegmentedButton(
            f, values=list(LANGUAGE_LABELS.values()), variable=self._vars["language"]), r)
        self._vars["custom_vocab"] = ctk.StringVar()
        r = self._labelled(f, "Names / terms", ctk.CTkEntry(
            f, textvariable=self._vars["custom_vocab"],
            placeholder_text="Comma separated, spelled exactly (e.g. Hossam, Masri Flow)"), r)
        r = self._switch(f, "codeswitch_prompt", "Local models: hint English words (code-switching prompt)", r)
        self._vars["initial_prompt"] = ctk.StringVar()
        r = self._labelled(f, "Local prompt", ctk.CTkEntry(
            f, textvariable=self._vars["initial_prompt"], placeholder_text="Optional: replaces the built-in prompt"), r)
        r = self._switch(f, "chunking_enabled", "Long recordings: process in parallel while I keep talking", r)

        r = self._section(f, "App", r)
        r = self._switch(f, "restore_clipboard", "Restore my clipboard after pasting", r)
        r = self._switch(f, "show_idle_pill", "Show the floating pill when idle", r)
        r = self._switch(f, "start_with_windows", "Start Masri Flow when I sign in to Windows", r)
        r = self._section(f, "Files", r)
        self._hint(f, f"Settings and logs: {paths.app_data_dir()}", r)

    # ----------------------------------------------------------- API keys tab

    def _build_keys(self, f: ctk.CTkScrollableFrame) -> None:
        r = self._section(f, "API keys", 0)
        r = self._hint(f, "Keys are stored in the Windows Credential Manager, never in settings.json. Environment "
                          "variables (e.g. GEMINI_API_KEY) are used when no key is saved here.", r)
        for provider, (label, _env) in secrets_store.PROVIDERS.items():
            box = ctk.CTkFrame(f)
            box.grid(row=r, column=0, columnspan=3, sticky="we", pady=4)
            box.grid_columnconfigure(0, weight=1)
            header = ctk.CTkFrame(box, fg_color="transparent")
            header.grid(row=0, column=0, columnspan=3, sticky="we", padx=10, pady=(8, 0))
            title = label + ("   (used by Cloud mode)" if provider == "google" else "")
            ctk.CTkLabel(header, text=title, font=ctk.CTkFont(weight="bold")).pack(side="left")
            status = ctk.CTkLabel(header, text="")
            status.pack(side="right")
            entry = ctk.CTkEntry(box, show="•", placeholder_text="Paste a new key to save or replace it")
            entry.grid(row=1, column=0, sticky="we", padx=10, pady=8)
            ctk.CTkButton(box, text="Save", width=70, command=lambda p=provider: self._save_key(p)).grid(
                row=1, column=1, padx=(0, 6), pady=8)
            ctk.CTkButton(box, text="Remove", width=70, fg_color="gray30",
                          command=lambda p=provider: self._remove_key(p)).grid(row=1, column=2, padx=(0, 10), pady=8)
            self._key_rows[provider] = {"status": status, "entry": entry}
            r += 1

    # ------------------------------------------------------------ form <-> data

    def _load_form(self, s: AppSettings) -> None:
        if self._win is None:
            return
        v = self._vars
        v["processing_mode"].set(PROCESSING_LABELS.get(s.processing_mode, PROCESSING_LABELS["cloud"]))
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
        d.processing_mode = _invert(PROCESSING_LABELS).get(v["processing_mode"].get(), "cloud")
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
            self._status.configure(text=str(exc), text_color=ERR_COLOR)
            return
        try:
            self._on_save(draft)
        except Exception as exc:
            logger.exception("Applying settings failed")
            self._status.configure(text=f"Could not apply: {exc}", text_color=ERR_COLOR)
            return
        self._status.configure(text="Saved ✓", text_color=OK_COLOR)

    # ---------------------------------------------------------- dynamic parts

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
        self._hotkey_note.configure(text=note, text_color=MUTED_COLOR)

    def _on_hotkey_picked(self, label: str) -> None:
        for spec in HOTKEYS.values():
            if spec.label == label:
                self._set_hotkey(spec.id)
                return

    def _detect_hotkey(self) -> None:
        if self._on_capture_hotkey is None:
            return
        self._detect_btn.configure(text="Press a key…", state="disabled")
        self._hotkey_note.configure(text="Press the key or mouse side button you want to use (Esc to cancel).",
                                    text_color=WARN_COLOR)

        def done(hotkey_id: str | None, message: str) -> None:
            def show() -> None:
                if self._win is None:
                    return
                self._detect_btn.configure(text="Detect key…", state="normal")
                if hotkey_id:
                    self._set_hotkey(hotkey_id)
                    self._status.configure(text=f"Dictation key: {message} — press Save to keep it",
                                           text_color=OK_COLOR)
                else:
                    self._set_hotkey(self._hotkey_id)
                    if message:
                        self._hotkey_note.configure(text=message, text_color=ERR_COLOR)

            self._host.post(show)

        self._on_capture_hotkey(done)

    def _update_mode_panels(self) -> None:
        local = _invert(PROCESSING_LABELS).get(self._vars["processing_mode"].get()) == "local"
        (self._local_panel if local else self._cloud_panel).grid()
        (self._cloud_panel if local else self._local_panel).grid_remove()

    def _update_enhancer_widgets(self) -> None:
        if self._vars["local_enhance_with_ai"].get():
            self._enhancer_panel.grid()
        else:
            self._enhancer_panel.grid_remove()
        provider = _invert(PROVIDER_LABELS).get(self._vars["llm_provider"].get(), "google")
        self._llm_model_box.configure(values=LLM_MODELS_BY_PROVIDER.get(provider, []))
        self._llm_base_url_entry.configure(state="normal" if provider == "openai-compatible" else "disabled")
        self._refresh_key_status()

    def _on_llm_provider_changed(self) -> None:
        provider = _invert(PROVIDER_LABELS).get(self._vars["llm_provider"].get(), "google")
        models = LLM_MODELS_BY_PROVIDER.get(provider, [])
        if self._vars["llm_model"].get() not in models:
            self._vars["llm_model"].set(models[0] if models else "")
        self._update_enhancer_widgets()

    @staticmethod
    def _key_text(provider: str) -> tuple[str, str]:
        source = secrets_store.key_source(provider)
        if source == "stored":
            return "Key saved ✓", OK_COLOR
        if source == "env":
            return f"Using {secrets_store.env_source_name(provider)} ✓", OK_COLOR
        if provider == "openai-compatible":
            return "No key (fine for local servers)", MUTED_COLOR
        return "No key yet", WARN_COLOR

    def _refresh_key_status(self) -> None:
        if self._win is None:
            return
        for provider, row in self._key_rows.items():
            text, color = self._key_text(provider)
            row["status"].configure(text=text, text_color=color)
        text, color = self._key_text("google")
        self._cloud_key_label.configure(text=f"Gemini API key: {text}", text_color=color)
        provider = _invert(PROVIDER_LABELS).get(self._vars["llm_provider"].get(), "google")
        text, color = self._key_text(provider)
        self._llm_key_label.configure(text=f"{PROVIDER_LABELS[provider]} key: {text}", text_color=color)

    def _save_key(self, provider: str) -> None:
        entry = self._key_rows[provider]["entry"]
        value = entry.get().strip()
        if not value:
            self._status.configure(text="Paste a key first", text_color=WARN_COLOR)
            return
        try:
            secrets_store.set_key(provider, value)
        except secrets_store.SecretStoreError as exc:
            self._status.configure(text=str(exc), text_color=ERR_COLOR)
            return
        entry.delete(0, "end")
        self._status.configure(text=f"{PROVIDER_LABELS[provider]} key saved ✓", text_color=OK_COLOR)
        self._refresh_key_status()
        self._on_keys_changed()

    def _remove_key(self, provider: str) -> None:
        try:
            secrets_store.delete_key(provider)
        except secrets_store.SecretStoreError as exc:
            self._status.configure(text=str(exc), text_color=ERR_COLOR)
            return
        self._status.configure(text=f"{PROVIDER_LABELS[provider]} key removed", text_color=MUTED_COLOR)
        self._refresh_key_status()
        self._on_keys_changed()

    def _browse_models_dir(self) -> None:
        current = self._vars["models_dir"].get().strip() or str(paths.default_models_dir())
        chosen = filedialog.askdirectory(parent=self._win, initialdir=current, title="Models folder")
        if chosen:
            self._vars["models_dir"].set(str(Path(chosen)))

    # ---------------------------------------------------------------- testing

    def _run_test(self, kind: str, button: ctk.CTkButton, label: ctk.CTkLabel, fn: TestCallback) -> None:
        try:
            draft = self._collect()
        except ValueError as exc:
            label.configure(text=str(exc), text_color=ERR_COLOR)
            return
        button.configure(state="disabled")
        label.configure(text="Testing…", text_color=MUTED_COLOR)

        def work() -> None:
            try:
                ok, message = fn(draft)
            except Exception as exc:
                ok, message = False, str(exc)

            def show() -> None:
                if self._win is None:
                    return
                button.configure(state="normal")
                label.configure(text=message[:300], text_color=OK_COLOR if ok else ERR_COLOR)

            self._host.post(show)

        threading.Thread(target=work, name=f"test-{kind}", daemon=True).start()

    def _test_cloud(self) -> None:
        self._run_test("cloud", self._cloud_test_btn, self._cloud_test_label, self._on_test_cloud)

    def _test_enhancer(self) -> None:
        self._run_test("enhancer", self._llm_test_btn, self._llm_test_label, self._on_test_enhancer)
