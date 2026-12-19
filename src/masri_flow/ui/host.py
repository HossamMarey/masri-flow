"""Single Tk/CustomTkinter UI thread shared by the floating pill and the Settings window.

Tk is not thread-safe, so every widget lives on this one thread; everything else talks to it
through :meth:`UiHost.post`.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Callable

import customtkinter as ctk

logger = logging.getLogger(__name__)

POLL_MS = 30


class UiHost:
    def __init__(self) -> None:
        self._queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._tickers: list[Callable[[], None]] = []
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stopping = False
        self.root: ctk.CTk | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="ui-thread", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=10.0):
            raise RuntimeError("UI thread failed to start")

    def post(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` on the UI thread (safe to call from any thread)."""
        self._queue.put(fn)

    def add_ticker(self, fn: Callable[[], None]) -> None:
        """Call ``fn`` on every UI poll (used for animations). Call from the UI thread."""
        self._tickers.append(fn)

    def stop(self, timeout: float = 3.0) -> None:
        """Close every window and end the UI thread (waits for it unless called from it)."""
        self._stopping = True
        self.post(self._quit)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    # ------------------------------------------------------------------ internals

    def _run(self) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        root = ctk.CTk()
        root.withdraw()
        root.title("Masri Flow")
        self.root = root
        self._ready.set()
        root.after(POLL_MS, self._poll)
        try:
            root.mainloop()
        finally:
            self.root = None

    def _poll(self) -> None:
        root = self.root
        if root is None:
            return
        while True:
            try:
                fn = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                fn()
            except Exception:
                logger.exception("UI task failed")
            if self.root is None:
                return
        for ticker in self._tickers:
            try:
                ticker()
            except Exception:
                logger.exception("UI ticker failed")
        if not self._stopping:
            root.after(POLL_MS, self._poll)

    def _quit(self) -> None:
        root = self.root
        if root is not None:
            root.quit()
            root.destroy()
            self.root = None
