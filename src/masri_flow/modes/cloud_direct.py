"""Mode A — Direct Cloud: trim silence -> compress -> Gemini transcribes *and* cleans up in one call."""

from __future__ import annotations

import logging
import time
from typing import Callable

import numpy as np

from masri_flow.audio.encode import encode
from masri_flow.audio.vad import trim_silence
from masri_flow.cloud import prompts
from masri_flow.cloud.gemini import GeminiClient, GeminiError
from masri_flow.config import AppSettings
from masri_flow.modes.base import ModeNotReady, Problem, StageResult

logger = logging.getLogger(__name__)


class CloudModeError(RuntimeError):
    pass


class CloudDirectMode:
    id = "cloud"

    def __init__(
        self,
        settings: AppSettings,
        gemini: GeminiClient,
        on_codec_fallback: Callable[[str], None] | None = None,
    ) -> None:
        self._settings = settings
        self._gemini = gemini
        self._on_codec_fallback = on_codec_fallback

    # ---------------------------------------------------------------- DictationMode

    def label(self) -> str:
        return self._settings.cloud_model

    def device(self) -> str:
        return "cloud"

    @property
    def enhancer(self) -> None:
        return None  # Gemini already returns cleaned text

    def problem(self) -> Problem | None:
        if not self._gemini.api_key():
            return Problem("Add your Gemini API key to use Cloud mode", "API keys")
        return None

    def prepare(self, on_stage: Callable[[str], None]) -> None:
        problem = self.problem()
        if problem:
            raise ModeNotReady(problem)

    def release(self) -> None:
        pass

    def transcribe(self, audio: np.ndarray, previous_text: str) -> StageResult:
        t0 = time.perf_counter()
        trimmed = trim_silence(audio)
        if not trimmed.has_speech:
            return StageResult("", time.perf_counter() - t0, f"{trimmed.original_sec:.1f}s, no speech, not sent")

        codec = self._codec()
        try:
            reply, encoded = self._send(trimmed.audio, codec, previous_text)
        except GeminiError as exc:
            if not (exc.unsupported_media and codec == "opus" and self._settings.upload_codec == "auto"):
                raise CloudModeError(str(exc)) from exc
            logger.warning("Gemini refused Ogg/Opus (%s); switching uploads to MP3", exc)
            if self._on_codec_fallback:
                self._on_codec_fallback("mp3")
            codec = "mp3"
            try:
                reply, encoded = self._send(trimmed.audio, codec, previous_text)
            except GeminiError as retry_exc:
                raise CloudModeError(str(retry_exc)) from retry_exc

        detail = (
            f"{trimmed.original_sec:.1f}s -> {trimmed.speech_sec:.1f}s after VAD, "
            f"{len(encoded.data) / 1024:.0f} KB {codec}, {reply.input_tokens}+{reply.output_tokens} tokens, "
            f"API {reply.elapsed_sec:.2f}s"
        )
        return StageResult(_clean(reply.text), time.perf_counter() - t0, detail)

    # --------------------------------------------------------------------- helpers

    def _codec(self) -> str:
        return self._settings.upload_codec if self._settings.upload_codec in ("opus", "mp3") else "opus"

    def _send(self, audio: np.ndarray, codec: str, previous_text: str):
        s = self._settings
        encoded = encode(audio, codec)
        system = prompts.with_vocabulary(prompts.TRANSCRIBE_SYSTEM_PROMPT, s.custom_vocab)
        hint = ("The speech is Egyptian Arabic." if s.language == "ar"
                else "Transcribe it in the language(s) actually spoken.")
        prompt = "\n\n".join(p for p in (prompts.context_block(previous_text), f"Transcribe this audio. {hint}") if p)
        reply = self._gemini.generate_from_audio(
            s.cloud_model, system, encoded.data, encoded.mime_type, prompt, s.cloud_timeout_sec
        )
        return reply, encoded


def _clean(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'“”«»":
        text = text[1:-1].strip()
    return text
