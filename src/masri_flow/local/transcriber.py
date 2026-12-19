"""Local speech-to-text engine backed by faster-whisper + built-in Silero VAD."""

from __future__ import annotations

import gc
import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from masri_flow.config import DEFAULT_CODESWITCH_PROMPT, AppSettings, ModelSpec
from masri_flow.local.cuda_setup import configure_cuda_dlls
from masri_flow.local.model_manager import ModelManager

configure_cuda_dlls()

from faster_whisper import WhisperModel  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    text: str
    language: str
    duration_sec: float
    elapsed_sec: float
    model_id: str
    device_used: str


class Transcriber:
    """Thread-safe wrapper around WhisperModel with hot model switching and VRAM cleanup."""

    def __init__(self, settings: AppSettings, models: ModelManager) -> None:
        self._settings = settings
        self._models = models
        self._lock = threading.Lock()
        self._model: WhisperModel | None = None
        self._loaded_model_id: str | None = None
        self._loaded_device: str | None = None
        self._active_device: str = settings.device

    @property
    def active_device(self) -> str:
        return self._active_device

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def loaded_model_id(self) -> str | None:
        return self._loaded_model_id

    def unload(self) -> None:
        """Free the model (and its VRAM), e.g. when switching to Direct Cloud mode."""
        with self._lock:
            if self._model is None:
                return
            logger.info("Unloading model: %s", self._loaded_model_id)
            del self._model
            self._model = None
            self._loaded_model_id = None
            self._loaded_device = None
            gc.collect()

    def load_model(
        self,
        spec: ModelSpec | None = None,
        device: str | None = None,
        on_stage: Callable[[str], None] | None = None,
    ) -> str:
        """Load or hot-swap a downloaded model. Returns the device actually used ('cuda' or 'cpu').

        Raises ModelNotDownloaded when the model has not been downloaded in the model manager.
        """
        target_spec = spec or self._settings.active_model()
        target_device = device or self._settings.device
        compute_type = self._settings.compute_type or target_spec.default_compute_type
        model_path = self._models.require(target_spec.id)

        with self._lock:
            if (
                self._model is not None
                and self._loaded_model_id == target_spec.id
                and self._loaded_device == target_device
            ):
                return self._active_device

            # Free the previous model first so 4 GB of VRAM stays clean
            if self._model is not None:
                logger.info("Unloading previous model: %s", self._loaded_model_id)
                del self._model
                self._model = None
                self._loaded_model_id = None
                gc.collect()

            if target_device == "cuda":
                configure_cuda_dlls()  # picks up a GPU runtime pack installed since start-up
            if on_stage is not None:
                on_stage(f"Loading {target_spec.id} on {target_device.upper()}...")
            t0 = time.perf_counter()
            try:
                self._model = WhisperModel(
                    str(model_path), device=target_device, compute_type=compute_type, cpu_threads=8
                )
                self._active_device = target_device
            except Exception as exc:
                if target_device != "cuda":
                    raise
                logger.warning("CUDA load failed (%s). Falling back to CPU int8.", exc)
                self._model = WhisperModel(str(model_path), device="cpu", compute_type="int8", cpu_threads=8)
                self._active_device = "cpu"

            self._loaded_model_id = target_spec.id
            self._loaded_device = self._active_device
            logger.info("Loaded '%s' on %s in %.2fs", target_spec.id, self._active_device, time.perf_counter() - t0)
            return self._active_device

    def transcribe(self, audio: np.ndarray) -> TranscriptionResult:
        """Transcribe 16 kHz mono float32 audio."""
        if audio.size == 0:
            return TranscriptionResult("", self._settings.language, 0.0, 0.0, self._settings.model_id,
                                       self._active_device)
        if self._model is None:
            self.load_model()

        with self._lock:
            assert self._model is not None
            t0 = time.perf_counter()
            lang = None if self._settings.language == "auto" else self._settings.language
            if self._settings.initial_prompt.strip():
                prompt: str | None = self._settings.initial_prompt.strip()
            elif self._settings.codeswitch_prompt:
                prompt = DEFAULT_CODESWITCH_PROMPT
            else:
                prompt = None

            segments, info = self._model.transcribe(
                audio,
                language=lang,
                beam_size=self._settings.beam_size,
                vad_filter=self._settings.vad_filter,
                vad_parameters={"min_silence_duration_ms": 350},
                condition_on_previous_text=False,
                initial_prompt=prompt,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            return TranscriptionResult(
                text=text,
                language=getattr(info, "language", lang or "ar"),
                duration_sec=float(audio.size) / 16000.0,
                elapsed_sec=time.perf_counter() - t0,
                model_id=self._loaded_model_id or self._settings.model_id,
                device_used=self._active_device,
            )
