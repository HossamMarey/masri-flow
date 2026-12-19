"""Main coordinator for Masri Flow: hotkey / pill -> mic -> processing mode -> paste.

Two user-selectable processing modes (see ``modes/``):
  * Direct Cloud  — silence-trimmed, Opus-compressed audio -> Gemini (transcribe + clean up).
  * Local/Hybrid — faster-whisper on this PC -> optional text-only enhancement.
"""

from __future__ import annotations

import ctypes
import dataclasses
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from logging.handlers import RotatingFileHandler
from typing import Any

import numpy as np
import pyperclip

from masri_flow import autostart, paths, secrets_store
from masri_flow.audio import SAMPLE_RATE, AudioRecorder, ChunkingConfig
from masri_flow.audio.encode import encode
from masri_flow.cloud.gemini import GeminiClient, GeminiError
from masri_flow.cloud.sidecar import SidecarClient
from masri_flow.cloud.text_enhancer import TextEnhancer
from masri_flow.config import (
    MODELS,
    AppSettings,
    hotkey_label,
    is_first_run,
    load_settings,
    save_settings,
)
from masri_flow.hotkey_listener import HotkeyListener
from masri_flow.injector import inject_text
from masri_flow.local import cuda_setup
from masri_flow.local import model_manager as mm
from masri_flow.local import runtime_pack as rp
from masri_flow.local.model_manager import ModelManager, ModelState
from masri_flow.local.runtime_pack import GpuRuntimePack, PackState
from masri_flow.local.transcriber import Transcriber
from masri_flow.modes import controller as mc
from masri_flow.modes.cloud_direct import CloudDirectMode
from masri_flow.modes.controller import ModeController, ModeState
from masri_flow.modes.local_hybrid import LocalHybridMode
from masri_flow.pipeline import DictationSession
from masri_flow.ui.host import UiHost
from masri_flow.ui.onboarding import OnboardingWindow
from masri_flow.ui.overlay import StatusOverlay
from masri_flow.ui.settings_window import SettingsWindow
from masri_flow.ui.tray import TrayController

logger = logging.getLogger("masri_flow")

# Changing any of these means the processing mode has to be (re)prepared.
MODE_FIELDS = ("processing_mode", "model_id", "device", "compute_type", "models_dir", "cloud_model")
ENHANCER_FIELDS = ("local_enhance_with_ai", "llm_provider", "llm_model", "llm_base_url")


def _setup_logging() -> None:
    handlers: list[logging.Handler] = [
        RotatingFileHandler(paths.logs_dir() / "masri-flow.log", maxBytes=1_000_000, backupCount=2,
                            encoding="utf-8"),
    ]
    if sys.stderr is not None:  # None under pythonw.exe (start with Windows)
        try:
            sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
            sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:
            pass
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )
    for noisy in ("httpx", "httpx2", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _acquire_single_instance() -> object | None:
    """Named mutex so a second launch does not register a second hotkey (double pastes)."""
    if sys.platform != "win32":
        return object()
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, f"Local\\{paths.APP_NAME}-single-instance")
    if kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
        return None
    return handle


def _test_tone() -> np.ndarray:
    return (0.05 * np.sin(2 * np.pi * 220 * np.arange(SAMPLE_RATE) / SAMPLE_RATE)).astype(np.float32)


class MasriFlowApp:
    def __init__(self) -> None:
        self._first_run = is_first_run()
        self._settings: AppSettings = load_settings()
        self._hotkeys = HotkeyListener(on_action=self._on_hotkey_action)
        self._busy = False
        self._last_text = ""
        self._gpu_present: bool | None = None

        self._host = UiHost()
        self._overlay = StatusOverlay(
            self._host,
            on_click=self._toggle_recording,
            on_open_settings=self._open_settings,
            on_hide_pill=lambda: self.update_settings(show_idle_pill=False),
            on_quit=self._on_quit,
        )
        self._recorder = AudioRecorder(on_level=self._overlay.set_level)

        # Services
        self._gemini = GeminiClient()
        self._sidecar = SidecarClient()  # only started for non-Gemini text enhancers
        self._models = ModelManager(self._settings.resolved_models_dir)
        self._gpu_pack = GpuRuntimePack()
        self._enhancer = TextEnhancer(self._settings, self._gemini, self._sidecar)
        self._transcriber = Transcriber(self._settings, self._models)

        # Modes
        self._modes = ModeController(
            self._settings,
            {
                "cloud": CloudDirectMode(self._settings, self._gemini,
                                         on_codec_fallback=lambda codec: self.update_settings(upload_codec=codec)),
                "local": LocalHybridMode(self._settings, self._transcriber, self._models, self._enhancer),
            },
            on_change=self._on_mode_state,
        )
        self._models.add_listener(self._on_model_state)
        self._gpu_pack.add_listener(self._on_pack_state)

        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine")
        self._asr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chunk-speech")
        self._refine_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="chunk-enhance")
        self._session: DictationSession | None = None

        self._settings_window = SettingsWindow(
            self._host,
            self._settings,
            models=self._models,
            gpu_pack=self._gpu_pack,
            gpu_present=self._has_nvidia_gpu,
            on_save=lambda draft: self.update_settings(**dataclasses.asdict(draft)),
            on_test_cloud=self._test_cloud,
            on_test_enhancer=self._test_enhancer,
            active_local_model=lambda: self._transcriber.loaded_model_id,
            on_keys_changed=self._reactivate,
            on_capture_hotkey=self.capture_hotkey,
            on_cancel_capture=lambda: self._hotkeys.cancel_capture(),
        )
        self._onboarding = OnboardingWindow(self._host, on_cloud_key=self._onboard_cloud_key,
                                            on_choose_local=self._onboard_local)
        self._tray = TrayController(
            settings=self._settings,
            on_update=self.update_settings,
            is_downloaded=lambda model_id: self._models.local_path(model_id) is not None,
            on_open_settings=self._open_settings,
            on_copy_last=self._on_copy_last,
            on_quit=self._on_quit,
        )

    # ------------------------------------------------------------------ lifecycle

    def run(self) -> None:
        self._host.start()
        self._overlay.start(idle_pill=self._settings.show_idle_pill)
        self._overlay.set_hint(self._hint_text())
        self._hotkeys.configure(self._settings.hotkey, self._settings.mode)
        self._hotkeys.start()
        if self._settings.start_with_windows != autostart.is_enabled():
            autostart.set_enabled(self._settings.start_with_windows)

        if self._first_run and self._gemini.api_key():
            self._first_run = False  # key already available (saved earlier or GEMINI_API_KEY): just start
        elif self._first_run:
            self._onboarding.open()
        self._reactivate()
        self._worker.submit(self._enhancer.warm_up)

        logger.info("Masri Flow %s started. Mode: %s. Hotkey: %s (%s)", paths.APP_VERSION,
                    self._settings.processing_mode, self._settings.hotkey, self._settings.mode)
        try:
            self._tray.run()  # blocks on the main thread until Quit
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        self._hotkeys.stop()
        if self._recorder.is_recording:
            self._recorder.stop()
        self._overlay.stop()
        self._host.stop()
        self._sidecar.close()
        for pool in (self._asr_pool, self._refine_pool, self._worker):
            pool.shutdown(wait=False, cancel_futures=True)

    def _has_nvidia_gpu(self) -> bool:
        if self._gpu_present is None:
            self._gpu_present = cuda_setup.nvidia_gpu_present()
        return self._gpu_present

    # ------------------------------------------------------------ mode lifecycle

    def _reactivate(self) -> None:
        self._worker.submit(self._modes.activate)

    def _on_mode_state(self, state: ModeState) -> None:
        if state.status == mc.PREPARING:
            self._tray.set_state("loading", state.message)
            self._overlay.show("loading", state.message, progress=None)
        elif state.status == mc.READY:
            self._tray.set_state("idle", state.message)
            self._overlay.show("done", state.message, auto_hide_ms=1800)
        elif state.status == mc.NEEDS_SETUP:
            self._tray.set_state("error", state.message)
            if not self._first_run:
                self._overlay.show("error", state.message, auto_hide_ms=4000)
        else:
            self._tray.set_state("error", f"Error: {state.message}")
            self._overlay.show("error", f"Error: {state.message}", auto_hide_ms=5000)

    def _on_model_state(self, model_id: str, state: ModelState) -> None:
        """A finished download of the selected model makes Local mode usable right away."""
        self._tray.refresh()
        if (state.status == mm.DOWNLOADED and self._settings.processing_mode == "local"
                and model_id == self._settings.model_id and not self._modes.state.ready):
            self._reactivate()

    def _on_pack_state(self, state: PackState) -> None:
        if (state.status == rp.INSTALLED and self._settings.processing_mode == "local"
                and self._settings.device == "cuda" and self._transcriber.active_device != "cuda"):
            self._reactivate()  # switch from the CPU fallback to the GPU

    # ---------------------------------------------------------------- dictation

    def _hint_text(self) -> str:
        verb = "hold" if self._settings.mode == "hold" else "press"
        return f"Click or {verb} {hotkey_label(self._settings.hotkey)} to dictate"

    def _on_hotkey_action(self, action: str) -> None:
        """Called on the hotkey dispatcher thread with start / stop / toggle / cancel."""
        if action == "start":
            self._begin_recording()
        elif action == "stop":
            if self._recorder.is_recording:
                self._finish_recording()
        elif action == "toggle":
            self._toggle_recording()
        elif action == "cancel":
            self._cancel_recording()

    def _cancel_recording(self) -> None:
        """The hotkey turned out to be part of a shortcut (e.g. Ctrl+C): drop the recording."""
        if not self._recorder.is_recording:
            return
        self._recorder.stop()
        self._session = None
        self._overlay.hide()
        self._set_idle_state()
        logger.info("Recording cancelled (hotkey used in a shortcut)")

    def capture_hotkey(self, callback) -> None:
        """Settings > "Detect key…": report the next key / side button pressed."""
        self._hotkeys.capture(callback)

    def _toggle_recording(self) -> None:
        if self._recorder.is_recording:
            self._finish_recording()
        else:
            self._begin_recording()

    def _begin_recording(self) -> None:
        if self._busy or self._recorder.is_recording:
            return
        state = self._modes.state
        if state.status == mc.PREPARING:
            self._overlay.show("loading", state.message or "Still getting ready...", auto_hide_ms=1500)
            return
        if state.status == mc.NEEDS_SETUP and state.problem is not None:
            self._overlay.show("error", state.problem.message, auto_hide_ms=3500)
            self._open_settings(state.problem.settings_tab)
            return
        if state.status == mc.ERROR:
            self._overlay.show("error", f"Retrying after error: {state.message}", auto_hide_ms=2500)
            self._reactivate()
            return

        session = DictationSession(self._modes.active, self._asr_pool, self._refine_pool)
        cfg = self._settings
        self._recorder.configure(
            on_chunk=session.add_chunk,
            chunking=ChunkingConfig(enabled=cfg.chunking_enabled, min_sec=cfg.chunk_min_sec,
                                    silence_sec=cfg.chunk_silence_sec, max_sec=cfg.chunk_max_sec),
        )
        try:
            started = self._recorder.start()
        except Exception as exc:
            logger.exception("Microphone error")
            self._overlay.show("error", f"Microphone error: {exc}", auto_hide_ms=3500)
            return
        if started:
            self._session = session
            self._tray.set_state("recording", f"Listening ({self._modes.active.label()})")
            self._overlay.show("recording", "Listening...")

    def _finish_recording(self) -> None:
        audio = self._recorder.stop()
        session, self._session = self._session, None
        if session is not None:
            session.add_chunk(audio)  # ignored when it is only a sliver / accidental tap
        if session is None or session.chunk_count == 0:
            self._overlay.hide()
            self._set_idle_state()
            return

        self._busy = True
        if self._settings.processing_mode == "cloud":
            label = "Transcribing with Gemini..."
        else:
            label = "Transcribing + AI cleanup..." if self._enhancer.enabled else "Transcribing..."
        self._tray.set_state("transcribing", label)
        self._overlay.show("transcribing", label)
        self._worker.submit(self._finish_session, session)

    def _finish_session(self, session: DictationSession) -> None:
        try:
            result = session.finish()
            for chunk in result.chunks:
                logger.info(
                    "chunk %d: %.1fs audio | speech %.2fs | enhance %s | %s | raw: %s",
                    chunk.index + 1, chunk.audio_sec, chunk.asr_sec,
                    f"{chunk.refine_sec:.2f}s" if chunk.used_llm else ("-" if not chunk.error else "failed"),
                    chunk.detail or chunk.error or "", chunk.raw_text,
                )
            if not result.text:
                if result.errors:
                    self._overlay.show("error", f"Error: {result.errors[0]}", auto_hide_ms=4500)
                else:
                    self._overlay.show("done", "No speech detected", auto_hide_ms=900)
                return
            self._last_text = result.text
            logger.info("[%s | %s | %d chunk(s)%s] %s", result.model_id, result.device_used.upper(),
                        len(result.chunks), " | enhanced" if result.used_llm else "", result.text)
            inject_text(result.text, restore_clipboard=self._settings.restore_clipboard)
            self._overlay.show("done", result.text, auto_hide_ms=1600)
        except Exception as exc:
            logger.exception("Dictation error")
            self._overlay.show("error", f"Error: {exc}", auto_hide_ms=2500)
        finally:
            self._busy = False
            self._set_idle_state()

    def _set_idle_state(self) -> None:
        state = self._modes.state
        if state.ready:
            self._tray.set_state("idle", state.message)

    # ----------------------------------------------------------------- settings

    def _open_settings(self, tab: str | None = None) -> None:
        self._settings_window.open(tab)

    def update_settings(self, **changes: Any) -> None:
        """Apply changes to the live settings (shared by every component), persist, react."""
        previous = dataclasses.replace(self._settings)
        for name, value in changes.items():
            if name in AppSettings.__dataclass_fields__:
                setattr(self._settings, name, value)
        if self._settings.model_id not in MODELS:
            self._settings.model_id = previous.model_id
        changed = {n for n in AppSettings.__dataclass_fields__ if getattr(previous, n) != getattr(self._settings, n)}
        if not changed:
            return
        save_settings(self._settings)
        logger.info("Settings changed: %s", ", ".join(sorted(changed)))

        if changed & {"hotkey", "mode"}:
            self._hotkeys.configure(self._settings.hotkey, self._settings.mode)
            self._overlay.set_hint(self._hint_text())
        if "show_idle_pill" in changed:
            self._overlay.set_idle_pill(self._settings.show_idle_pill)
        if "start_with_windows" in changed and not autostart.set_enabled(self._settings.start_with_windows):
            self._overlay.show("error", "Could not change start-with-Windows", auto_hide_ms=3000)
        if changed & set(MODE_FIELDS):
            self._reactivate()
        if changed & set(ENHANCER_FIELDS) and self._enhancer.enabled:
            self._worker.submit(self._enhancer.warm_up)
            missing = self._enhancer.missing_key()
            if missing:
                self._overlay.show("error", f"Text enhancement needs a {self._settings.llm_provider} key",
                                   auto_hide_ms=3500)
        self._tray.refresh()
        self._settings_window.refresh()

    # Tests run on a Settings background thread with the *draft* settings, so the user can try a
    # model before saving it.

    def _test_cloud(self, draft: AppSettings) -> tuple[bool, str]:
        if not self._gemini.api_key():
            return False, "No Gemini API key yet (API keys tab)"
        codecs = [draft.upload_codec] if draft.upload_codec in ("opus", "mp3") else ["opus", "mp3"]
        t0 = time.perf_counter()
        for codec in codecs:
            encoded = encode(_test_tone(), codec)
            try:
                self._gemini.generate_from_audio(draft.cloud_model, "Transcribe the audio. Reply with nothing if "
                                                 "there is no speech.", encoded.data, encoded.mime_type, "",
                                                 draft.cloud_timeout_sec)
            except GeminiError as exc:
                if exc.unsupported_media and codec == "opus" and len(codecs) > 1:
                    self.update_settings(upload_codec="mp3")
                    continue
                return False, str(exc)
            note = "" if codec == "opus" else " (Opus refused, using MP3)"
            return True, f"OK — {draft.cloud_model} accepted {codec.upper()} audio in {time.perf_counter() - t0:.1f}s{note}"
        return False, "Gemini refused every audio format"

    def _test_enhancer(self, draft: AppSettings) -> tuple[bool, str]:
        result = TextEnhancer(draft, self._gemini, self._sidecar).test()
        if result.used_llm:
            return True, f"OK in {result.elapsed_sec:.1f}s: {result.text}"
        return False, f"Failed: {result.error}"

    # --------------------------------------------------------------- onboarding

    def _onboard_cloud_key(self, key: str) -> tuple[bool, str]:
        secrets_store.set_key("google", key)
        try:
            self._gemini.generate(self._settings.cloud_model, "Reply with the single word OK.", ["ping"],
                                  timeout_sec=15, max_output_tokens=16)
        except GeminiError as exc:
            if exc.status in (400, 401, 403):
                secrets_store.delete_key("google")
            return False, str(exc)
        self._first_run = False
        if self._settings.processing_mode != "cloud":
            self.update_settings(processing_mode="cloud")
        else:
            self._reactivate()
        return True, f"Key works ✓  Now hold {hotkey_label(self._settings.hotkey)} and speak."

    def _onboard_local(self) -> None:
        self._first_run = False
        self.update_settings(processing_mode="local")
        self._open_settings("Mode")

    # -------------------------------------------------------------------- misc

    def _on_copy_last(self) -> None:
        if self._last_text:
            pyperclip.copy(self._last_text)
            self._overlay.show("done", "Copied last transcript", auto_hide_ms=1000)

    def _on_quit(self) -> None:
        self._tray.stop()


def main() -> None:
    _setup_logging()
    if _acquire_single_instance() is None:
        logger.info("Masri Flow is already running (look for the mic icon near the clock).")
        return
    exit_code = 0
    try:
        MasriFlowApp().run()
    except Exception:
        logger.exception("Masri Flow crashed")
        exit_code = 1
    finally:
        # Hard exit: Tk objects must never be finalized on the main thread (Tcl lives on the UI
        # thread), and download / worker threads must not keep the process alive after Quit.
        logging.shutdown()
        os._exit(exit_code)


if __name__ == "__main__":
    main()
