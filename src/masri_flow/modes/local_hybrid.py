"""Mode B — Local / Hybrid: faster-whisper on this PC, then (optionally) text-only cloud clean-up."""

from __future__ import annotations

from typing import Callable

import numpy as np

from masri_flow.cloud.text_enhancer import TextEnhancer
from masri_flow.config import AppSettings
from masri_flow.local.model_manager import ModelManager, ModelNotDownloaded
from masri_flow.local.transcriber import Transcriber
from masri_flow.modes.base import ModeNotReady, Problem, StageResult


class LocalHybridMode:
    id = "local"

    def __init__(
        self,
        settings: AppSettings,
        transcriber: Transcriber,
        models: ModelManager,
        enhancer: TextEnhancer,
    ) -> None:
        self._settings = settings
        self._transcriber = transcriber
        self._models = models
        self._enhancer = enhancer

    def label(self) -> str:
        return self._transcriber.loaded_model_id or self._settings.model_id

    def device(self) -> str:
        return self._transcriber.active_device

    @property
    def enhancer(self) -> TextEnhancer | None:
        return self._enhancer if self._settings.llm_enabled else None

    def problem(self) -> Problem | None:
        if self._models.local_path(self._settings.model_id) is None:
            label = self._settings.active_model().label
            return Problem(f"Download a local model first ({label})", "Mode")
        return None

    def prepare(self, on_stage: Callable[[str], None]) -> None:
        problem = self.problem()
        if problem:
            raise ModeNotReady(problem)
        try:
            self._transcriber.load_model(self._settings.active_model(), self._settings.device, on_stage=on_stage)
        except ModelNotDownloaded as exc:
            raise ModeNotReady(Problem(str(exc), "Mode")) from exc

    def release(self) -> None:
        self._transcriber.unload()

    def transcribe(self, audio: np.ndarray, previous_text: str) -> StageResult:
        result = self._transcriber.transcribe(audio)
        return StageResult(result.text.strip(), result.elapsed_sec)
