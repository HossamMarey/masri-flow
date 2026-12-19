"""Application configuration and Egyptian Arabic model registry."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

from masri_flow import paths, secrets_store

logger = logging.getLogger(__name__)

SETTINGS_VERSION = 2


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    repo_id: str
    description: str
    default_compute_type: str = "int8"
    size_mb: int = 0  # download size, shown in Settings
    accuracy: str = ""  # labels shown in the model manager
    speed: str = ""


MODELS: dict[str, ModelSpec] = {
    "turbo-egy": ModelSpec(
        id="turbo-egy",
        label="Large-v3 Turbo Egyptian (INT8 - Recommended)",
        repo_id="Marwan101/whisper-large-v3-turbo-egyptian-arabic-ct2-int8",
        description="High accuracy Egyptian Arabic, pre-quantized INT8. Best default for a 4 GB GPU.",
        default_compute_type="int8",
        size_mb=776,
        accuracy="Very high",
        speed="Fast on GPU",
    ),
    "turbo-codeswitch": ModelSpec(
        id="turbo-codeswitch",
        label="Large-v3 Turbo Egyptian + English (Code-Switching)",
        repo_id="Abdallah151/faster-whisper-egyptian-code-switching-large-v3-turbo",
        description="Egyptian Arabic mixed with English tech/work terms. Converted to INT8 when loaded.",
        default_compute_type="int8",
        size_mb=1543,
        accuracy="Very high (best with English)",
        speed="Fast on GPU",
    ),
    "medium-egy": ModelSpec(
        id="medium-egy",
        label="Whisper Medium Egyptian (Balanced)",
        repo_id="nabbra/whisper-medium-egyptian-arabic-ct2",
        description="Whisper Medium fine-tuned for Egyptian Arabic. Converted to INT8 when loaded.",
        default_compute_type="int8",
        size_mb=1457,
        accuracy="High",
        speed="Medium",
    ),
    "small-egy": ModelSpec(
        id="small-egy",
        label="Whisper Small Egyptian (Fastest / Lightest)",
        repo_id="moeshawky/faster-whisper-small-egyptian-arabic",
        description="Fastest and lightest Egyptian Arabic model. Good for CPU-only machines.",
        default_compute_type="int8",
        size_mb=461,
        accuracy="Good",
        speed="Fastest, OK on CPU",
    ),
}

DEFAULT_MODEL_ID = "turbo-egy"

# Files needed from a CTranslate2 faster-whisper repo.
MODEL_FILE_PATTERNS = [
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
]


def settings_path() -> Path:
    return paths.app_data_dir() / "settings.json"


DEFAULT_CODESWITCH_PROMPT = (
    "أنا بتكلم بالعامية المصرية وبخلط معاها كلمات English طبيعي زي: "
    "meeting, project, deadline, email, code, API, backend, frontend, server, database, "
    "GitHub, Python, React, TypeScript, Windows, laptop, WhatsApp, YouTube, Google."
)


@dataclass(frozen=True)
class LlmPreset:
    id: str
    label: str
    provider: str  # anthropic | google | openai | groq | openai-compatible
    model: str


# Direct Cloud mode: Gemini models that accept audio (any other id can be typed in Settings).
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_AUDIO_MODELS: list[str] = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash", "gemini-3.5-flash"]

# Suggested models per provider for the text enhancer (any other id can be typed in).
# "google" calls Gemini directly from Python; the others go through the Node sidecar.
LLM_MODELS_BY_PROVIDER: dict[str, list[str]] = {
    "google": GEMINI_AUDIO_MODELS,
    "anthropic": ["claude-haiku-4-5", "claude-sonnet-4-5"],
    "openai": ["gpt-4o-mini", "gpt-4.1-mini"],
    "groq": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
    "openai-compatible": [],
}

PROVIDER_ENV_KEYS: dict[str, str] = {p: env for p, (_, env) in secrets_store.PROVIDERS.items()}

# Hotkeys live in masri_flow.hotkeys; re-exported here for existing imports.
from masri_flow.hotkeys import DEFAULT_HOTKEY, HOTKEYS, hotkey_label  # noqa: E402,F401


@dataclass
class AppSettings:
    # --- Processing mode ---
    # "cloud": audio -> silence trim -> Opus -> Gemini (transcribe + clean up in one call)
    # "local": audio -> faster-whisper on this PC -> (optional) text-only enhancement
    processing_mode: str = "cloud"

    # --- Direct Cloud mode ---
    cloud_model: str = DEFAULT_GEMINI_MODEL
    cloud_timeout_sec: float = 20.0
    upload_codec: str = "auto"    # "auto" (Opus, falls back to MP3 if rejected) | "opus" | "mp3"

    # --- Local mode ---
    model_id: str = DEFAULT_MODEL_ID
    device: str = "cuda"          # "cuda" or "cpu"
    compute_type: str = "int8"    # "int8" fits GTX 1650 4GB VRAM comfortably
    models_dir: str = ""          # "" = default (%LOCALAPPDATA%\MasriFlow\models)
    local_enhance_with_ai: bool = False   # "Enhance text with Cloud AI" (text only, never audio)

    # --- Dictation behaviour ---
    mode: str = "hold"            # "hold" (push-to-talk) or "toggle"
    hotkey: str = DEFAULT_HOTKEY  # Left Ctrl (see masri_flow.hotkeys for the choices)
    language: str = "auto"        # "auto" (Arabic + English) or "ar"
    beam_size: int = 3
    vad_filter: bool = True
    restore_clipboard: bool = True
    codeswitch_prompt: bool = True
    initial_prompt: str = ""
    custom_vocab: str = ""        # comma separated names/terms that must be spelled exactly

    # --- Long-recording chunking (process chunks while the user keeps talking) ---
    chunking_enabled: bool = True
    chunk_min_sec: float = 5.0        # start looking for a pause after this much audio
    chunk_silence_sec: float = 0.45   # pause length that triggers a cut
    chunk_max_sec: float = 25.0       # hard cut even without a pause (Whisper window is 30s)

    # --- Text enhancer used by Local mode (API keys live in the Credential Manager) ---
    llm_provider: str = "google"      # google | anthropic | openai | groq | openai-compatible
    llm_model: str = DEFAULT_GEMINI_MODEL
    llm_base_url: str = ""            # only for "openai-compatible" (OpenRouter, Ollama, LM Studio...)
    llm_timeout_sec: float = 8.0      # on timeout/error the raw text is pasted instead

    # --- App ---
    show_idle_pill: bool = True       # small always-visible floating pill you can click to dictate
    start_with_windows: bool = True   # open quietly in the tray at Windows sign-in

    # Bumped when a migration must run once on existing settings files (see _migrate_settings).
    settings_version: int = SETTINGS_VERSION

    @property
    def llm_enabled(self) -> bool:
        """The text enhancer only runs in Local mode (Direct Cloud already returns clean text)."""
        return self.processing_mode == "local" and self.local_enhance_with_ai

    def active_model(self) -> ModelSpec:
        return MODELS.get(self.model_id, MODELS[DEFAULT_MODEL_ID])

    def resolved_models_dir(self) -> Path:
        path = Path(self.models_dir) if self.models_dir.strip() else paths.default_models_dir()
        path.mkdir(parents=True, exist_ok=True)
        return path


def _import_legacy_settings() -> dict | None:
    """One-time import of the old `<project>/settings.json` used by the first prototype."""
    if paths.FROZEN:
        return None
    legacy = paths.source_dir() / "settings.json"
    legacy_cache = paths.source_dir() / "models_cache"
    raw: dict = {}
    if legacy.is_file():
        try:
            loaded = json.loads(legacy.read_text(encoding="utf-8"))
            raw = loaded if isinstance(loaded, dict) else {}
            logger.info("Imported settings from %s", legacy)
        except (OSError, json.JSONDecodeError):
            raw = {}
    if legacy_cache.is_dir() and any(legacy_cache.glob("models--*")) and not raw.get("models_dir"):
        raw["models_dir"] = str(legacy_cache)  # keep already-downloaded models
        logger.info("Using already-downloaded models in %s", legacy_cache)
    return raw or None


def _migrate_plaintext_keys(raw: dict) -> None:
    """Move any API keys an older version wrote into settings.json into Credential Manager."""
    keys = raw.pop("llm_api_keys", None)
    if not isinstance(keys, dict):
        return
    for provider, value in keys.items():
        if provider in secrets_store.PROVIDERS and isinstance(value, str) and value.strip():
            try:
                secrets_store.set_key(provider, value)
            except secrets_store.SecretStoreError:
                logger.warning("Could not migrate the %s key; re-enter it in Settings", provider)


def _migrate_v02_fields(raw: dict) -> bool:
    """v0.2 had a separate cloud transcription engine (OpenAI/Groq) and `llm_enabled`."""
    changed = False
    if "processing_mode" not in raw and "asr_engine" in raw:
        raw["processing_mode"] = "cloud" if raw.get("asr_engine") == "cloud" else "local"
        changed = True
    if "llm_enabled" in raw:
        raw.setdefault("local_enhance_with_ai", bool(raw.pop("llm_enabled")))
        changed = True
    if "llm_custom_vocab" in raw:
        raw.setdefault("custom_vocab", raw.pop("llm_custom_vocab"))
        changed = True
    for dropped in ("asr_engine", "asr_cloud_provider", "asr_cloud_model"):
        changed |= raw.pop(dropped, None) is not None
    return changed


def _migrate_settings_version(raw: dict) -> bool:
    """Run one-time upgrades for settings files written by older versions."""
    version = raw.get("settings_version", 1)
    if not isinstance(version, int):
        version = 1
    if version >= SETTINGS_VERSION:
        return False
    if version < 2:
        # v0.4: starting with Windows became the default. Older files saved `false` only
        # because that was the old default, so switch it on once; the user can turn it off.
        raw["start_with_windows"] = True
    raw["settings_version"] = SETTINGS_VERSION
    return True


def is_first_run() -> bool:
    return not settings_path().exists()


def load_settings() -> AppSettings:
    raw: dict | None = None
    path = settings_path()
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = None
    else:
        raw = _import_legacy_settings()

    if raw is None:
        return AppSettings()

    plaintext_keys_found = "llm_api_keys" in raw
    _migrate_plaintext_keys(raw)
    migrated = _migrate_v02_fields(raw)
    migrated |= _migrate_settings_version(raw)
    valid_fields = set(AppSettings.__dataclass_fields__)
    settings = AppSettings(**{k: v for k, v in raw.items() if k in valid_fields})
    if settings.model_id not in MODELS:
        settings.model_id = DEFAULT_MODEL_ID
    if settings.processing_mode not in ("cloud", "local"):
        settings.processing_mode = "cloud"
    if not path.exists() or plaintext_keys_found or migrated:
        save_settings(settings)  # persist the import / drop plaintext keys from disk
    return settings


def save_settings(settings: AppSettings) -> None:
    settings_path().write_text(
        json.dumps(asdict(settings), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
