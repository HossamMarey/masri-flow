"""Gemini API (standard ``generateContent``, not the Live API) via the official google-genai SDK."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

from google import genai
from google.genai import errors, types

from masri_flow import secrets_store

logger = logging.getLogger(__name__)

PROVIDER = "google"


class GeminiError(RuntimeError):
    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status

    @property
    def unsupported_media(self) -> bool:
        """The API refused the audio format (used to fall back from Opus to MP3)."""
        text = str(self).lower()
        return self.status in (400, 415) and any(
            hint in text for hint in ("mime", "unsupported", "audio format", "invalid audio", "media type")
        )


@dataclass(frozen=True)
class GeminiReply:
    text: str
    elapsed_sec: float
    input_tokens: int = 0
    output_tokens: int = 0


class GeminiClient:
    """Thread-safe; one SDK client per API key, created lazily and reused (keeps TLS warm)."""

    def __init__(self, base_url: str = "") -> None:
        self._base_url = base_url  # test hook: point the SDK at a fake server
        self._lock = threading.Lock()
        self._clients: dict[tuple[str, int], genai.Client] = {}
        # Lowest thinking level each model accepted (newer models refuse MINIMAL).
        self._thinking: dict[str, types.ThinkingLevel | None] = {}

    @staticmethod
    def api_key() -> str:
        return secrets_store.get_key(PROVIDER)

    def _client(self, api_key: str, timeout_sec: float) -> genai.Client:
        timeout_ms = int(timeout_sec * 1000)
        cache_key = (api_key, timeout_ms)
        with self._lock:
            client = self._clients.get(cache_key)
            if client is None:
                http = types.HttpOptions(
                    timeout=timeout_ms,
                    retry_options=types.HttpRetryOptions(attempts=1),  # dictation can't wait on retries
                    **({"base_url": self._base_url} if self._base_url else {}),
                )
                client = genai.Client(api_key=api_key, http_options=http)
                self._clients[cache_key] = client
            return client

    def generate(
        self,
        model: str,
        system: str,
        parts: list[types.Part | str],
        timeout_sec: float,
        max_output_tokens: int = 2048,
    ) -> GeminiReply:
        api_key = self.api_key()
        if not api_key:
            raise GeminiError("no Gemini API key (add it in Settings > API keys)")
        levels: list[types.ThinkingLevel | None] = [types.ThinkingLevel.MINIMAL, types.ThinkingLevel.LOW, None]
        if model in self._thinking:
            levels = [self._thinking[model]]
        t0 = time.perf_counter()
        for i, level in enumerate(levels):
            config = types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.0,
                max_output_tokens=max_output_tokens,
                thinking_config=types.ThinkingConfig(thinking_level=level) if level else None,
            )
            try:
                response = self._client(api_key, timeout_sec).models.generate_content(
                    model=model, contents=parts, config=config
                )
                self._thinking[model] = level
                break
            except errors.APIError as exc:
                message = _api_error_message(exc)
                if exc.code == 400 and "thinking" in message.lower() and i + 1 < len(levels):
                    logger.info("%s refused thinking level %s; trying %s", model, level, levels[i + 1])
                    continue
                raise GeminiError(message, status=int(exc.code or 0)) from exc
            except Exception as exc:  # network errors, timeouts
                raise GeminiError(f"Gemini request failed: {exc}") from exc

        usage = response.usage_metadata
        return GeminiReply(
            text=(response.text or "").strip(),
            elapsed_sec=time.perf_counter() - t0,
            input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
        )

    def generate_from_audio(
        self, model: str, system: str, audio: bytes, mime_type: str, prompt: str, timeout_sec: float
    ) -> GeminiReply:
        parts: list[types.Part | str] = [types.Part.from_bytes(data=audio, mime_type=mime_type)]
        if prompt:
            parts.append(prompt)
        return self.generate(model, system, parts, timeout_sec)


def _api_error_message(exc: errors.APIError) -> str:
    message = getattr(exc, "message", "") or str(exc)
    status = getattr(exc, "status", "") or ""
    if exc.code in (401, 403):
        return f"Gemini rejected the API key ({message})"
    if exc.code == 404:
        return f"Gemini model not found ({message})"
    if exc.code == 429:
        return f"Gemini rate limit / quota reached ({message})"
    return f"Gemini error {exc.code} {status}: {message}".strip()
