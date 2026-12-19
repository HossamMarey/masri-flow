"""Mode A: silence trimming, compression, and the Gemini request built by CloudDirectMode."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import FakeGemini
from masri_flow import secrets_store
from masri_flow.audio import SAMPLE_RATE
from masri_flow.audio.encode import decode, encode
from masri_flow.audio.vad import trim_silence
from masri_flow.cloud.gemini import GeminiClient, GeminiError
from masri_flow.config import AppSettings
from masri_flow.modes.base import ModeNotReady
from masri_flow.modes.cloud_direct import CloudDirectMode, CloudModeError


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


# ------------------------------------------------------------------ VAD


def test_vad_cuts_long_pauses_but_keeps_all_speech(speech: np.ndarray) -> None:
    half = speech.size // 2
    padded = np.concatenate([_silence(2), speech[:half], _silence(3), speech[half:], _silence(2)])
    result = trim_silence(padded)
    assert result.has_speech
    assert result.original_sec == pytest.approx(padded.size / SAMPLE_RATE)
    # 7 s of silence added around ~6.3 s of speech: nearly all of it goes, the speech stays
    assert speech.size / SAMPLE_RATE * 0.85 <= result.speech_sec <= speech.size / SAMPLE_RATE + 1.2
    assert result.removed_sec > 5.5


def test_vad_returns_nothing_for_silence_or_noise() -> None:
    assert not trim_silence(_silence(5)).has_speech
    rng = np.random.default_rng(0)
    assert not trim_silence((0.003 * rng.standard_normal(SAMPLE_RATE * 3)).astype(np.float32)).has_speech
    assert not trim_silence(np.empty(0, dtype=np.float32)).has_speech


# ---------------------------------------------------------------- encoding


@pytest.mark.parametrize("codec,magic,mime,max_bytes_per_sec", [
    ("opus", b"OggS", "audio/ogg", 4000),
    ("mp3", None, "audio/mp3", 5000),
])
def test_encode_is_small_and_decodes_back(speech: np.ndarray, codec, magic, mime, max_bytes_per_sec) -> None:
    encoded = encode(speech, codec)
    seconds = speech.size / SAMPLE_RATE
    assert encoded.mime_type == mime
    assert len(encoded.data) / seconds < max_bytes_per_sec          # raw 16-bit PCM is 32 000 B/s
    if magic:
        assert encoded.data.startswith(magic)
    decoded = decode(encoded.data)
    assert decoded.size / SAMPLE_RATE == pytest.approx(seconds, abs=0.15)
    assert float(np.sqrt(np.mean(decoded**2))) > 0.01                 # not silence


def test_unknown_codec_rejected() -> None:
    with pytest.raises(ValueError):
        encode(_silence(1), "flac9000")


# --------------------------------------------------------------- the mode


def _mode(fake_gemini: str, **overrides) -> tuple[CloudDirectMode, AppSettings, list[str]]:
    settings = AppSettings(processing_mode="cloud", **overrides)
    fallbacks: list[str] = []

    def on_fallback(codec: str) -> None:
        fallbacks.append(codec)
        settings.upload_codec = codec

    return CloudDirectMode(settings, GeminiClient(base_url=fake_gemini), on_fallback), settings, fallbacks


def test_needs_a_key(fake_gemini: str) -> None:
    mode, _, _ = _mode(fake_gemini)
    assert mode.problem() is not None and mode.problem().settings_tab == "API keys"
    with pytest.raises(ModeNotReady):
        mode.prepare(lambda _m: None)
    secrets_store.set_key("google", "AIza-test")
    assert mode.problem() is None


def test_sends_trimmed_opus_and_returns_clean_text(fake_gemini: str, speech: np.ndarray) -> None:
    secrets_store.set_key("google", "AIza-test")
    mode, _, _ = _mode(fake_gemini, custom_vocab="Hossam, Masri Flow", cloud_model="gemini-3.5-flash-lite")
    audio = np.concatenate([_silence(3), speech, _silence(3)])

    result = mode.transcribe(audio, previous_text="الجزء اللي فات")

    assert result.text == "عندي meeting الساعة 3:30"
    sent = FakeGemini.requests[-1]
    assert "gemini-3.5-flash-lite:generateContent" in sent["path"]
    assert sent["key"] == "AIza-test"
    assert sent["mime"] == "audio/ogg" and sent["audio"].startswith(b"OggS")
    assert decode(sent["audio"]).size / SAMPLE_RATE < audio.size / SAMPLE_RATE - 4   # silence was cut
    assert "Never add, drop, summarise, paraphrase or answer" in sent["system"]
    assert "Hossam, Masri Flow" in sent["system"]                                   # vocabulary
    assert any("الجزء اللي فات" in t for t in sent["texts"])                         # previous-chunk context
    config = sent["body"]["generationConfig"]
    assert config["temperature"] == 0
    assert "tokens" in result.detail and "after VAD" in result.detail


def test_silence_is_never_uploaded(fake_gemini: str) -> None:
    secrets_store.set_key("google", "AIza-test")
    mode, _, _ = _mode(fake_gemini)
    result = mode.transcribe(_silence(4), "")
    assert result.text == "" and "not sent" in result.detail
    assert FakeGemini.requests == []


def test_falls_back_to_mp3_when_opus_is_refused(fake_gemini: str, speech: np.ndarray) -> None:
    secrets_store.set_key("google", "AIza-test")
    FakeGemini.refuse_mime = {"audio/ogg"}
    mode, settings, fallbacks = _mode(fake_gemini)

    assert mode.transcribe(speech, "").text == FakeGemini.reply
    assert [r["mime"] for r in FakeGemini.requests] == ["audio/ogg", "audio/mp3"]
    assert fallbacks == ["mp3"] and settings.upload_codec == "mp3"

    mode.transcribe(speech, "")                     # remembered: straight to MP3 next time
    assert FakeGemini.requests[-1]["mime"] == "audio/mp3"


def test_api_errors_surface_with_a_readable_message(fake_gemini: str, speech: np.ndarray) -> None:
    secrets_store.set_key("google", "bad-key")
    FakeGemini.status, FakeGemini.error = 403, "API key not valid"
    mode, _, _ = _mode(fake_gemini)
    with pytest.raises(CloudModeError, match="rejected the API key"):
        mode.transcribe(speech, "")


def test_gemini_client_error_flags() -> None:
    assert GeminiError("Unsupported MIME type: audio/ogg", status=400).unsupported_media
    assert not GeminiError("quota", status=429).unsupported_media


def test_thinking_level_falls_back_for_models_that_refuse_minimal(fake_gemini: str, speech: np.ndarray) -> None:
    secrets_store.set_key("google", "AIza-test")
    FakeGemini.refuse_minimal_thinking = True
    mode, _, _ = _mode(fake_gemini, cloud_model="gemini-3.8-flash")
    assert mode.transcribe(speech, "").text == FakeGemini.reply
    assert [r["thinking"] for r in FakeGemini.requests] == ["MINIMAL", "LOW"]
    mode.transcribe(speech, "")                     # remembered per model
    assert FakeGemini.requests[-1]["thinking"] == "LOW" and len(FakeGemini.requests) == 3
