"""Owns which processing mode is active and its lifecycle state.

States: ``preparing`` -> ``ready`` | ``needs_setup`` (missing key / model) | ``error``.
The tray, the pill and the hotkey handler all read the state from here.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Callable

from masri_flow.config import AppSettings
from masri_flow.modes.base import DictationMode, ModeNotReady, Problem

logger = logging.getLogger(__name__)

PREPARING = "preparing"
READY = "ready"
NEEDS_SETUP = "needs_setup"
ERROR = "error"


@dataclass(frozen=True)
class ModeState:
    mode_id: str
    status: str
    message: str = ""
    problem: Problem | None = None

    @property
    def ready(self) -> bool:
        return self.status == READY


class ModeController:
    def __init__(
        self,
        settings: AppSettings,
        modes: dict[str, DictationMode],
        on_change: Callable[[ModeState], None],
    ) -> None:
        self._settings = settings
        self._modes = modes
        self._on_change = on_change
        self._lock = threading.Lock()
        self._state = ModeState(settings.processing_mode, PREPARING, "Starting...")

    @property
    def active(self) -> DictationMode:
        return self._modes.get(self._settings.processing_mode, self._modes["cloud"])

    @property
    def state(self) -> ModeState:
        with self._lock:
            return self._state

    def _set(self, state: ModeState) -> None:
        with self._lock:
            self._state = state
        self._on_change(state)

    def activate(self) -> ModeState:
        """(Re)prepare the selected mode. Blocking: call it on the engine worker thread."""
        mode = self.active
        for other in self._modes.values():
            if other is not mode:
                other.release()  # e.g. leaving Local frees the GPU memory
        self._set(ModeState(mode.id, PREPARING, "Preparing..."))
        try:
            mode.prepare(lambda message: self._set(ModeState(mode.id, PREPARING, message)))
        except ModeNotReady as exc:
            state = ModeState(mode.id, NEEDS_SETUP, exc.problem.message, exc.problem)
        except Exception as exc:
            logger.exception("Could not prepare %s mode", mode.id)
            state = ModeState(mode.id, ERROR, str(exc))
        else:
            state = ModeState(mode.id, READY, f"Ready · {mode.label()} · {mode.device().upper()}")
        self._set(state)
        return state

    def check(self) -> ModeState:
        """Re-validate a ready/needs-setup mode cheaply (e.g. after an API key was saved)."""
        mode = self.active
        problem = mode.problem()
        current = self.state
        if problem and current.status == READY:
            self._set(ModeState(mode.id, NEEDS_SETUP, problem.message, problem))
        return self.state
