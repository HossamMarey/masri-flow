"""Settings persistence, migration from v0.2, and API key storage."""

from __future__ import annotations

import json

import pytest

from masri_flow import config, secrets_store
from masri_flow.config import AppSettings


def _write(raw: dict) -> None:
    config.settings_path().write_text(json.dumps(raw), encoding="utf-8")


def test_defaults_are_cloud_with_gemini() -> None:
    s = AppSettings()
    assert s.processing_mode == "cloud"
    assert s.cloud_model == "gemini-3.5-flash-lite"
    assert s.llm_provider == "google" and not s.llm_enabled


def test_round_trip_and_unknown_fields_ignored() -> None:
    config.save_settings(AppSettings(processing_mode="local", hotkey="f9", llm_timeout_sec=5.5))
    raw = json.loads(config.settings_path().read_text(encoding="utf-8"))
    assert "llm_enabled" not in raw                     # derived property, not stored
    raw.update(some_removed_option=1, model_id="no-such-model", processing_mode="weird")
    _write(raw)

    loaded = config.load_settings()
    assert (loaded.hotkey, loaded.llm_timeout_sec) == ("f9", 5.5)
    assert loaded.model_id == config.DEFAULT_MODEL_ID
    assert loaded.processing_mode == "cloud"


@pytest.mark.parametrize("engine,expected", [("local", "local"), ("cloud", "cloud")])
def test_v02_settings_are_migrated(engine: str, expected: str) -> None:
    _write({"asr_engine": engine, "asr_cloud_provider": "groq", "asr_cloud_model": "whisper-large-v3",
            "llm_enabled": True, "llm_custom_vocab": "Hossam", "model_id": "small-egy"})

    loaded = config.load_settings()

    assert loaded.processing_mode == expected            # existing users keep their engine
    assert loaded.local_enhance_with_ai is True
    assert loaded.custom_vocab == "Hossam"
    assert loaded.model_id == "small-egy"
    on_disk = json.loads(config.settings_path().read_text(encoding="utf-8"))
    assert not {"asr_engine", "asr_cloud_provider", "llm_enabled", "llm_custom_vocab"} & on_disk.keys()


def test_plaintext_keys_move_to_credential_manager(isolated_env) -> None:
    _write({"llm_api_keys": {"groq": "gsk-old", "bogus": "x"}})
    config.load_settings()
    assert isolated_env.store[(secrets_store.SERVICE, "groq")] == "gsk-old"
    assert "gsk-old" not in config.settings_path().read_text(encoding="utf-8")


def test_gemini_key_env_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    assert secrets_store.get_key("google") == ""
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-env")
    assert secrets_store.get_key("google") == "AIza-env"
    assert secrets_store.key_source("google") == "env"
    assert secrets_store.env_source_name("google") == "GOOGLE_API_KEY"
    secrets_store.set_key("google", "AIza-stored")
    assert secrets_store.get_key("google") == "AIza-stored"      # stored key wins
    secrets_store.delete_key("google")
    assert secrets_store.get_key("google") == "AIza-env"


def test_default_hotkey_is_left_ctrl() -> None:
    assert AppSettings().hotkey == "ctrl_l"
    assert config.hotkey_label("ctrl_r") == "Right Ctrl"
