"""API keys live in the Windows Credential Manager (via ``keyring``), never in settings.json.

Environment variables (e.g. ``ANTHROPIC_API_KEY``) still work as a fallback so existing
setups keep working.
"""

from __future__ import annotations

import logging
import os
import threading

import keyring
from keyring.errors import KeyringError

logger = logging.getLogger(__name__)

SERVICE = "MasriFlow"

# Provider id -> (label shown in the UI, environment variable fallback)
PROVIDERS: dict[str, tuple[str, str]] = {
    "google": ("Google Gemini", "GEMINI_API_KEY"),
    "anthropic": ("Anthropic (Claude)", "ANTHROPIC_API_KEY"),
    "openai": ("OpenAI", "OPENAI_API_KEY"),
    "groq": ("Groq", "GROQ_API_KEY"),
    "openai-compatible": ("Custom OpenAI-compatible (OpenRouter, Ollama, LM Studio...)", "OPENAI_COMPATIBLE_API_KEY"),
}

# Extra environment variables accepted per provider (checked after the main one).
ENV_ALIASES: dict[str, tuple[str, ...]] = {
    "google": ("GOOGLE_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY"),
}

_cache: dict[str, str] = {}
_lock = threading.Lock()


class SecretStoreError(RuntimeError):
    pass


def env_var_for(provider: str) -> str:
    return PROVIDERS.get(provider, ("", ""))[1]


def get_stored_key(provider: str) -> str:
    """Key saved through the app only (Credential Manager)."""
    with _lock:
        if provider in _cache:
            return _cache[provider]
    try:
        value = keyring.get_password(SERVICE, provider) or ""
    except KeyringError as exc:
        logger.warning("Credential Manager unavailable: %s", exc)
        value = ""
    with _lock:
        _cache[provider] = value
    return value


def _env_key(provider: str) -> tuple[str, str]:
    """(env var name, value) of the first environment variable that holds a key."""
    names = (env_var_for(provider), *ENV_ALIASES.get(provider, ()))
    for name in names:
        value = os.environ.get(name, "").strip() if name else ""
        if value:
            return name, value
    return "", ""


def get_key(provider: str) -> str:
    """Stored key first, then the provider's environment variable(s)."""
    stored = get_stored_key(provider).strip()
    if stored:
        return stored
    return _env_key(provider)[1]


def key_source(provider: str) -> str:
    """'stored', 'env' or '' (none) - for display only, never the key itself."""
    if get_stored_key(provider).strip():
        return "stored"
    return "env" if _env_key(provider)[1] else ""


def env_source_name(provider: str) -> str:
    """Which environment variable supplied the key (for display)."""
    return _env_key(provider)[0]


def set_key(provider: str, value: str) -> None:
    value = value.strip()
    try:
        if value:
            keyring.set_password(SERVICE, provider, value)
        else:
            delete_key(provider)
            return
    except KeyringError as exc:
        raise SecretStoreError(f"Could not save the key: {exc}") from exc
    with _lock:
        _cache[provider] = value


def delete_key(provider: str) -> None:
    try:
        keyring.delete_password(SERVICE, provider)
    except keyring.errors.PasswordDeleteError:
        pass  # nothing stored
    except KeyringError as exc:
        raise SecretStoreError(f"Could not delete the key: {exc}") from exc
    with _lock:
        _cache[provider] = ""
