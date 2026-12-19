"""The contract every processing mode fulfils, so the dictation pipeline never cares which is active."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Protocol

import numpy as np

if TYPE_CHECKING:
    from masri_flow.cloud.text_enhancer import TextEnhancer


@dataclass(frozen=True)
class Problem:
    """Why a mode cannot run yet, and which Settings tab fixes it."""

    message: str
    settings_tab: str  # "Mode" | "API keys"


class ModeNotReady(RuntimeError):
    def __init__(self, problem: Problem) -> None:
        super().__init__(problem.message)
        self.problem = problem


@dataclass
class StageResult:
    """Output of a mode's speech stage for one chunk of audio."""

    text: str
    elapsed_sec: float = 0.0
    detail: str = ""  # human-readable stats for the log (trim, upload size, tokens...)


class DictationMode(Protocol):
    id: str  # "cloud" | "local"

    def label(self) -> str: ...

    def device(self) -> str: ...

    def problem(self) -> Problem | None:
        """Cheap readiness check (no loading, no network)."""

    def prepare(self, on_stage: Callable[[str], None]) -> None:
        """Load / validate everything; raises ModeNotReady."""

    def release(self) -> None:
        """Free resources (VRAM) when another mode becomes active."""

    def transcribe(self, audio: np.ndarray, previous_text: str) -> StageResult: ...

    @property
    def enhancer(self) -> TextEnhancer | None:
        """Optional second stage (text-only clean-up), or None."""
