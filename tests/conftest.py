"""Shared test isolation and fakes: no test touches the real %APPDATA%, the Windows Credential
Manager, or any real cloud API."""

from __future__ import annotations

import base64
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import keyring
import numpy as np
import pytest
from keyring.backend import KeyringBackend
from keyring.errors import PasswordDeleteError

from masri_flow import secrets_store

DATA = Path(__file__).parent / "data"


class MemoryKeyring(KeyringBackend):
    priority = 1  # type: ignore[assignment]

    def __init__(self) -> None:
        super().__init__()
        self.store: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self.store.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.store[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        if (service, username) not in self.store:
            raise PasswordDeleteError("not found")
        del self.store[(service, username)]


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MASRI_FLOW_HOME", str(tmp_path / "home"))
    for provider, (_, env_name) in secrets_store.PROVIDERS.items():
        monkeypatch.delenv(env_name, raising=False)
        for alias in secrets_store.ENV_ALIASES.get(provider, ()):
            monkeypatch.delenv(alias, raising=False)
    previous = keyring.get_keyring()
    memory = MemoryKeyring()
    keyring.set_keyring(memory)
    secrets_store._cache.clear()  # noqa: SLF001
    yield memory
    keyring.set_keyring(previous)
    secrets_store._cache.clear()  # noqa: SLF001


@pytest.fixture(scope="session")
def speech() -> np.ndarray:
    """~6.3 s of real (synthesised) English speech, 16 kHz mono float32."""
    with wave.open(str(DATA / "speech_en.wav")) as wav:
        assert wav.getframerate() == 16000 and wav.getnchannels() == 1
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


# ------------------------------------------------------------------ fake Gemini API


class FakeGemini(BaseHTTPRequestHandler):
    """Minimal ``models/{model}:generateContent`` endpoint; steered per test via class attributes."""

    requests: list[dict] = []
    reply = "عندي meeting الساعة 3:30"
    refuse_mime: set[str] = set()
    status = 200
    error = ""
    refuse_minimal_thinking = False

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        cls = type(self)
        parts = body["contents"][0]["parts"]
        inline = next((p.get("inlineData") or p.get("inline_data") for p in parts
                       if p.get("inlineData") or p.get("inline_data")), None)
        record = {
            "path": self.path,
            "key": self.headers.get("x-goog-api-key"),
            "body": body,
            "mime": inline and (inline.get("mimeType") or inline.get("mime_type")),
            "audio": inline and base64.urlsafe_b64decode(inline["data"].replace("+", "-").replace("/", "_") + "=="),
            "texts": [p["text"] for p in parts if "text" in p],
            "system": " ".join(p.get("text", "") for p in body.get("systemInstruction", {}).get("parts", [])),
        }
        cls.requests.append(record)
        tc = body.get("generationConfig", {}).get("thinkingConfig") or {}
        thinking = tc.get("thinkingLevel") or tc.get("thinking_level")
        record["thinking"] = thinking
        if cls.refuse_minimal_thinking and thinking == "MINIMAL":
            self._send(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT",
                                       "message": "Thinking level MINIMAL is not supported for this model."}})
        elif record["mime"] in cls.refuse_mime:
            self._send(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT",
                                       "message": f"Unsupported MIME type: {record['mime']}"}})
        elif cls.status != 200:
            self._send(cls.status, {"error": {"code": cls.status, "status": "ERROR", "message": cls.error}})
        else:
            self._send(200, {
                "candidates": [{"content": {"role": "model", "parts": [{"text": cls.reply}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 42, "candidatesTokenCount": 7, "totalTokenCount": 49},
            })

    def _send(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture()
def fake_gemini():
    FakeGemini.requests, FakeGemini.reply = [], "عندي meeting الساعة 3:30"
    FakeGemini.refuse_mime, FakeGemini.status, FakeGemini.error = set(), 200, ""
    FakeGemini.refuse_minimal_thinking = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGemini)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
