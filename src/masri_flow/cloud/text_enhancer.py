"""Text-only clean-up of local transcripts ("Enhance text with Cloud AI" in Local mode).

Gemini is called directly from Python. Other providers (Anthropic, OpenAI, Groq, any
OpenAI-compatible server) go through the optional Node sidecar (Vercel AI SDK).
The enhancer never raises into the dictation pipeline: any failure falls back to the raw text.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from masri_flow import secrets_store
from masri_flow.cloud import prompts
from masri_flow.cloud.gemini import GeminiClient, GeminiError
from masri_flow.cloud.sidecar import SidecarClient, SidecarError
from masri_flow.config import AppSettings

logger = logging.getLogger(__name__)

TEST_SAMPLE = (
    "انا عندي ميتينج مع الكلاينت الساعه تلاتة ونص وعايز اراجع الـ ايه بي اي قبل الديدلاين بخمسه ايام"
)


@dataclass
class RefineResult:
    text: str
    used_llm: bool
    elapsed_sec: float = 0.0
    error: str = ""


class EnhancerError(RuntimeError):
    pass


class TextEnhancer:
    def __init__(
        self,
        settings: AppSettings,
        gemini: GeminiClient | None = None,
        sidecar: SidecarClient | None = None,
    ) -> None:
        self._settings = settings
        self._gemini = gemini or GeminiClient()
        self._sidecar = sidecar or SidecarClient()
        self._owns_sidecar = sidecar is None
        self._warned: set[str] = set()

    # ------------------------------------------------------------------ public

    @property
    def enabled(self) -> bool:
        return self._settings.llm_enabled

    def missing_key(self) -> str | None:
        """Name of the env var to set when the active provider has no API key."""
        provider = self._settings.llm_provider
        if provider == "openai-compatible" or secrets_store.get_key(provider):
            return None
        return secrets_store.env_var_for(provider) or "an API key"

    def warm_up(self) -> None:
        """Start the sidecar ahead of the first dictation (only needed for non-Gemini providers)."""
        if not self.enabled or self._settings.llm_provider == "google":
            return
        try:
            self._sidecar.warm_up()
        except SidecarError as exc:
            self._warn_once("warmup", f"AI sidecar unavailable: {exc}")

    def refine(self, raw_text: str, previous_text: str = "", force: bool = False) -> RefineResult:
        """Clean up ``raw_text``; ``force`` runs even when the enhancer is off (connection test)."""
        raw_text = raw_text.strip()
        if not raw_text or not (self.enabled or force):
            return RefineResult(text=raw_text, used_llm=False)
        t0 = time.perf_counter()
        try:
            cleaned = self._request(raw_text, previous_text)
        except EnhancerError as exc:
            self._warn_once(str(exc)[:80], f"Text enhancement skipped, using raw text: {exc}")
            return RefineResult(raw_text, False, time.perf_counter() - t0, str(exc))
        return RefineResult(cleaned, True, time.perf_counter() - t0)

    def test(self) -> RefineResult:
        return self.refine(TEST_SAMPLE, force=True)

    def close(self) -> None:
        if self._owns_sidecar:
            self._sidecar.close()

    # ----------------------------------------------------------------- internals

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(message)

    def _request(self, raw_text: str, previous_text: str) -> str:
        s = self._settings
        missing = self.missing_key()
        if missing:
            raise EnhancerError(f"no API key for '{s.llm_provider}' (set {missing})")
        system = prompts.with_vocabulary(prompts.ENHANCE_SYSTEM_PROMPT, s.custom_vocab)
        prompt = "\n\n".join(
            part for part in (prompts.context_block(previous_text), f"<transcript>\n{raw_text}\n</transcript>") if part
        )
        max_tokens = max(256, len(raw_text) * 3)

        if s.llm_provider == "google":
            try:
                reply = self._gemini.generate(s.llm_model, system, [prompt], s.llm_timeout_sec, max_tokens)
            except GeminiError as exc:
                raise EnhancerError(str(exc)) from exc
            return self._validate(raw_text, reply.text)

        payload = {
            "provider": s.llm_provider,
            "model": s.llm_model,
            "apiKey": secrets_store.get_key(s.llm_provider),
            "baseURL": s.llm_base_url,
            "system": system,
            "prompt": prompt,
            "temperature": 0,
            "maxOutputTokens": max_tokens,
            "timeoutMs": int(s.llm_timeout_sec * 1000),
        }
        try:
            body = self._sidecar.post("/generate", payload, timeout=s.llm_timeout_sec + 2.0)
        except SidecarError as exc:
            raise EnhancerError(str(exc)) from exc
        return self._validate(raw_text, str(body.get("text", "")))

    @staticmethod
    def _validate(raw_text: str, cleaned: str) -> str:
        cleaned = cleaned.strip()
        for tag in ("<transcript>", "</transcript>"):
            cleaned = cleaned.replace(tag, "")
        cleaned = cleaned.strip().strip('"').strip()
        if not cleaned:
            raise EnhancerError("model returned empty text")
        if len(raw_text) >= 20:
            ratio = len(cleaned) / len(raw_text)
            if ratio < 0.5 or ratio > 2.0:
                raise EnhancerError(f"model output length off ({ratio:.2f}x), likely not a clean-up")
        return cleaned
