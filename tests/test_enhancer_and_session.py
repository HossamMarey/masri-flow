"""TextEnhancer end to end (Gemini direct, and the Node sidecar against a fake OpenAI-compatible
API), plus ordering / fallback behaviour of DictationSession with any processing mode."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from masri_flow import secrets_store
from masri_flow.audio import SAMPLE_RATE
from masri_flow.config import AppSettings
from masri_flow.pipeline import DictationSession
from conftest import FakeGemini
from masri_flow.cloud.gemini import GeminiClient
from masri_flow.cloud.text_enhancer import EnhancerError, TextEnhancer
from masri_flow.modes.base import StageResult


class FakeOpenAI(BaseHTTPRequestHandler):
    """Minimal /chat/completions endpoint; behaviour is steered per test via class attributes."""

    requests: list[dict] = []
    reply = "I have a meeting at 3:30"
    status = 200
    delay = 0.0

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        type(self).requests.append({"auth": self.headers.get("authorization"), "body": body})
        time.sleep(type(self).delay)
        payload = {
            "id": "x", "object": "chat.completion", "created": 0, "model": body.get("model", "m"),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": type(self).reply}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        data = json.dumps(payload).encode()
        self.send_response(type(self).status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture()
def fake_api():
    FakeOpenAI.requests, FakeOpenAI.reply, FakeOpenAI.status, FakeOpenAI.delay = [], "I have a meeting at 3:30", 200, 0.0
    server = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


@pytest.fixture()
def refiner(fake_api):
    secrets_store.set_key("openai-compatible", "sk-test-123")
    settings = AppSettings(
        processing_mode="local",
        local_enhance_with_ai=True,
        llm_provider="openai-compatible",
        llm_model="fake-model",
        llm_base_url=fake_api,
        llm_timeout_sec=5.0,
        custom_vocab="Hossam, Masri Flow",
    )
    r = TextEnhancer(settings)
    yield r
    r.close()


RAW = "عندي ميتينج الساعه تلاتة ونص"


def test_refine_round_trip_through_ai_sdk(refiner: TextEnhancer) -> None:
    result = refiner.refine(RAW, previous_text="كلام قبل كده")
    assert result.used_llm, result.error
    assert result.text == "I have a meeting at 3:30"

    sent = FakeOpenAI.requests[-1]
    assert sent["auth"] == "Bearer sk-test-123"
    assert sent["body"]["model"] == "fake-model"
    assert sent["body"]["temperature"] == 0
    system = next(m["content"] for m in sent["body"]["messages"] if m["role"] == "system")
    user = next(m["content"] for m in sent["body"]["messages"] if m["role"] == "user")
    assert "Hossam, Masri Flow" in system            # custom vocabulary reaches the model
    assert f"<transcript>\n{RAW}\n</transcript>" in user
    assert "<previous>" in user                      # prior-chunk context is passed along


def test_http_error_falls_back_to_raw_text(refiner: TextEnhancer) -> None:
    FakeOpenAI.status = 500
    result = refiner.refine(RAW)
    assert not result.used_llm and result.text == RAW and result.error


def test_timeout_falls_back_to_raw_text(refiner: TextEnhancer) -> None:
    refiner._settings.llm_timeout_sec = 0.5  # noqa: SLF001
    FakeOpenAI.delay = 2.0
    result = refiner.refine(RAW)
    assert not result.used_llm and result.text == RAW


def test_runaway_output_is_rejected(refiner: TextEnhancer) -> None:
    long_raw = ("ده كلام طويل شوية عشان نتأكد من فحص الطول " * 3).strip()
    FakeOpenAI.reply = "Sure! Here is a long essay " * 40
    result = refiner.refine(long_raw)
    assert not result.used_llm and result.text == long_raw


def test_missing_key_is_reported_without_calling_the_api(fake_api: str) -> None:
    r = TextEnhancer(AppSettings(processing_mode="local", local_enhance_with_ai=True, llm_provider="anthropic"))
    assert r.missing_key() == "ANTHROPIC_API_KEY"
    result = r.refine(RAW)
    r.close()
    assert not result.used_llm and result.text == RAW and "ANTHROPIC_API_KEY" in result.error
    assert FakeOpenAI.requests == []


def test_disabled_refiner_returns_raw_untouched(fake_api: str) -> None:
    result = TextEnhancer(AppSettings(processing_mode="local", local_enhance_with_ai=False)).refine(RAW)
    assert result.text == RAW and not result.used_llm and not result.error


def test_validate_strips_wrapping_tags() -> None:
    assert TextEnhancer._validate("abc def", "<transcript>abc def</transcript>") == "abc def"  # noqa: SLF001
    with pytest.raises(EnhancerError):
        TextEnhancer._validate("abc", "   ")  # noqa: SLF001


def test_enhancer_only_runs_in_local_mode() -> None:
    assert not TextEnhancer(AppSettings(processing_mode="cloud", local_enhance_with_ai=True)).enabled
    assert TextEnhancer(AppSettings(processing_mode="local", local_enhance_with_ai=True)).enabled


def test_gemini_enhancer_calls_gemini_directly(fake_gemini: str) -> None:
    secrets_store.set_key("google", "AIza-1")
    FakeGemini.reply = "عندي meeting مع الـ client الساعة 3:30"
    settings = AppSettings(processing_mode="local", local_enhance_with_ai=True, llm_provider="google",
                           llm_model="gemini-3.5-flash-lite", custom_vocab="Masri Flow")
    enhancer = TextEnhancer(settings, gemini=GeminiClient(base_url=fake_gemini))
    result = enhancer.refine("عندي ميتينج مع الكلاينت الساعه تلاتة ونص", previous_text="قبل كده")
    enhancer.close()

    assert result.used_llm, result.error
    assert result.text == FakeGemini.reply
    sent = FakeGemini.requests[-1]
    assert sent["mime"] is None                                 # text only, never audio
    assert "<transcript>" in sent["texts"][0] and "<previous>" in sent["texts"][0]
    assert "Masri Flow" in sent["system"]


# ------------------------------------------------------------------ session ordering


class _FakeMode:
    """Speech stage whose first chunk is slow, to prove results are joined in spoken order."""

    id = "fake"

    def __init__(self, enhancer) -> None:
        self._enhancer = enhancer
        self.contexts: list[str] = []

    def label(self) -> str:
        return "fake-model"

    def device(self) -> str:
        return "cuda"

    @property
    def enhancer(self):
        return self._enhancer

    def transcribe(self, audio: np.ndarray, previous_text: str) -> StageResult:
        self.contexts.append(previous_text)
        marker = int(round(float(audio[0]) * 10))
        if marker == 9:
            raise RuntimeError("network down")
        time.sleep(0.4 if marker == 1 else 0.0)
        return StageResult(f"part{marker}", 0.01, "detail")


class _FakeEnhancer:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.contexts: list[str] = []

    def refine(self, raw: str, previous: str = "", force: bool = False):
        self.contexts.append(previous)
        return type("RR", (), {"text": raw.upper(), "used_llm": True, "elapsed_sec": 0.0, "error": ""})()


def _chunk(marker: int, seconds: float = 1.0) -> np.ndarray:
    return np.full(int(seconds * SAMPLE_RATE), marker / 10, dtype=np.float32)


@pytest.mark.parametrize("enhance", [True, False])
def test_session_joins_chunks_in_order_with_context(enhance: bool) -> None:
    enhancer = _FakeEnhancer(enabled=enhance)
    mode = _FakeMode(enhancer)
    with ThreadPoolExecutor(1) as asr, ThreadPoolExecutor(3) as ref:
        session = DictationSession(mode, asr, ref)  # type: ignore[arg-type]
        for marker in (1, 2, 3):
            assert session.add_chunk(_chunk(marker))
        assert not session.add_chunk(_chunk(4, seconds=0.1))   # sliver is dropped
        result = session.finish()

    assert result.raw_text == "part1 part2 part3"
    assert result.text == ("PART1 PART2 PART3" if enhance else "part1 part2 part3")
    assert mode.contexts == ["", "part1", "part2"]               # each chunk sees the previous one
    assert result.model_id == "fake-model" and result.device_used == "cuda"
    if enhance:
        assert sorted(enhancer.contexts) == ["", "part1", "part2"]


def test_failed_chunk_does_not_lose_the_others() -> None:
    with ThreadPoolExecutor(1) as asr, ThreadPoolExecutor(3) as ref:
        session = DictationSession(_FakeMode(None), asr, ref)  # type: ignore[arg-type]
        for marker in (1, 9, 3):
            session.add_chunk(_chunk(marker))
        result = session.finish()
    assert result.text == "part1 part3"
    assert result.chunks[1].error == "network down"
