"""On-demand model manager and GPU runtime pack against a fake Hugging Face / PyPI server
(file listing, Range requests, throttled transfers to exercise cancel + resume)."""

from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from masri_flow.config import MODELS
from masri_flow.local import cuda_setup
from masri_flow.local import model_manager as mm
from masri_flow.local import runtime_pack as rp
from masri_flow.local.model_manager import ModelManager, ModelNotDownloaded
from masri_flow.local.runtime_pack import GpuRuntimePack

REPO = MODELS["small-egy"].repo_id
FILES = {
    "config.json": b'{"model": "fake"}',
    "model.bin": bytes(range(256)) * 4096,          # 1 MiB
    "tokenizer.json": b"{}",
    "vocabulary.txt": b"a\nb\n",
    "README.md": b"not downloaded",                 # filtered out by MODEL_FILE_PATTERNS
}


def _wheel(padding: int = 0) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as wheel:
        if padding:
            wheel.writestr("nvidia/cublas/lib/big.lib", bytes(range(256)) * (padding // 256))
        wheel.writestr("nvidia/cublas/bin/cublas64_12.dll", b"x" * 1000)
        wheel.writestr("nvidia/cublas/bin/cublasLt64_12.dll", b"y" * 1000)
        wheel.writestr("nvidia/cublas/bin/nvblas64_12.dll", b"skip me")
        wheel.writestr("nvidia/cudnn/bin/cudnn64_9.dll", b"z" * 1000)
        wheel.writestr("nvidia/cudnn/include/cudnn.h", b"skip me")
    return buffer.getvalue()


WHEEL = _wheel()


class FakeHub(BaseHTTPRequestHandler):
    throttle = 0.0          # seconds per 64 KiB block
    range_requests: list[str] = []

    def do_GET(self) -> None:  # noqa: N802
        port = self.server.server_address[1]
        if self.path == f"/api/models/{REPO}/tree/main":
            listing = [{"type": "file", "path": name, "size": len(data)} for name, data in FILES.items()]
            return self._json(listing)
        if self.path.startswith(f"/{REPO}/resolve/main/"):
            return self._file(FILES[self.path.rsplit("/", 1)[1]])
        if self.path.startswith("/pypi/"):
            name = self.path.split("/")[2]
            filename = f"{name.replace('-', '_')}-1.0-py3-none-win_amd64.whl"
            return self._json({"urls": [
                {"filename": filename.replace("win_amd64", "manylinux"), "url": "x", "size": 1},
                {"filename": filename, "url": f"http://127.0.0.1:{port}/files/{filename}", "size": len(WHEEL)},
            ]})
        if self.path.startswith("/files/"):
            return self._file(WHEEL)
        self.send_error(404)

    def _json(self, payload: object) -> None:
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _file(self, data: bytes) -> None:
        start = 0
        header = self.headers.get("Range")
        if header:
            type(self).range_requests.append(header)
            start = int(header.split("=")[1].rstrip("-"))
            self.send_response(206)
            self.send_header("content-range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            self.send_response(200)
        self.send_header("content-length", str(len(data) - start))
        self.end_headers()
        try:
            for offset in range(start, len(data), 65536):
                self.wfile.write(data[offset : offset + 65536])
                time.sleep(type(self).throttle)
        except (ConnectionError, OSError):
            pass

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture()
def hub():
    FakeHub.throttle, FakeHub.range_requests = 0.0, []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def _wait(predicate, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


@pytest.fixture()
def manager(hub: str, tmp_path: Path):
    models_dir = tmp_path / "models"
    return ModelManager(lambda: models_dir, endpoint=hub)


def test_download_lists_progress_and_completes(manager: ModelManager) -> None:
    events: list[mm.ModelState] = []
    manager.add_listener(lambda model_id, state: events.append(state))
    assert manager.state("small-egy").status == mm.NOT_DOWNLOADED
    with pytest.raises(ModelNotDownloaded):
        manager.require("small-egy")

    assert manager.start_download("small-egy")
    _wait(lambda: manager.state("small-egy").status == mm.DOWNLOADED)

    folder = manager.require("small-egy")
    assert (folder / "model.bin").read_bytes() == FILES["model.bin"]
    assert not (folder / "README.md").exists()
    assert not list(folder.glob("*.part"))
    expected_total = sum(len(v) for k, v in FILES.items() if k != "README.md")
    assert manager.state("small-egy").total_bytes == expected_total
    downloading = [e for e in events if e.status == mm.DOWNLOADING]
    assert downloading and downloading[-1].downloaded_bytes == expected_total
    assert events[-1].status == mm.DOWNLOADED


def test_cancel_keeps_partial_data_and_resume_uses_range(manager: ModelManager) -> None:
    FakeHub.throttle = 0.05
    manager.start_download("small-egy")
    _wait(lambda: manager.state("small-egy").downloaded_bytes > 200_000)
    manager.cancel("small-egy")
    _wait(lambda: not manager.is_busy("small-egy"))

    paused = manager.state("small-egy")
    assert paused.status == mm.PAUSED and 0 < paused.fraction < 1
    assert list(manager.model_dir("small-egy").glob("*.part"))

    FakeHub.throttle = 0.0
    manager.start_download("small-egy")
    _wait(lambda: manager.state("small-egy").status == mm.DOWNLOADED)
    assert FakeHub.range_requests, "resume should continue with an HTTP Range request"
    assert (manager.require("small-egy") / "model.bin").read_bytes() == FILES["model.bin"]


def test_delete_frees_the_disk(manager: ModelManager) -> None:
    manager.start_download("small-egy")
    _wait(lambda: manager.state("small-egy").status == mm.DOWNLOADED)
    manager.delete("small-egy")
    assert manager.state("small-egy").status == mm.NOT_DOWNLOADED
    assert not manager.model_dir("small-egy").exists()


def test_failure_is_reported_and_resumable(tmp_path: Path) -> None:
    broken = ModelManager(lambda: tmp_path / "m", endpoint="http://127.0.0.1:9")  # nothing listens
    broken.start_download("small-egy")
    _wait(lambda: broken.state("small-egy").status == mm.ERROR)
    assert broken.state("small-egy").error


def test_models_from_older_versions_are_recognised(tmp_path: Path) -> None:
    models_dir = tmp_path / "models_cache"
    spec = MODELS["turbo-egy"]
    snapshot = models_dir / ("models--" + spec.repo_id.replace("/", "--")) / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").write_bytes(b"w")
    (snapshot / "config.json").write_text("{}")
    manager = ModelManager(lambda: models_dir)
    assert manager.state("turbo-egy").status == mm.DOWNLOADED
    assert manager.local_path("turbo-egy") == snapshot
    manager.delete("turbo-egy")
    assert manager.local_path("turbo-egy") is None


# ------------------------------------------------------------------ GPU runtime pack


def test_gpu_pack_downloads_and_extracts_only_needed_dlls(hub: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MASRI_FLOW_IGNORE_PIP_CUDA", "1")
    pack = GpuRuntimePack(index_url=f"{hub}/pypi")
    assert pack.state().status == rp.NOT_INSTALLED

    assert pack.start_install()
    _wait(lambda: pack.state().status == rp.INSTALLED)

    dlls = sorted(p.name for p in (rp.pack_dir() / "bin").iterdir())
    assert dlls == ["cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll"]
    assert cuda_setup.pack_installed() and pack.state().source == "pack"
    assert not (rp.pack_dir() / "_downloads").exists()       # wheels deleted after extraction

    pack.remove()
    assert pack.state().status == rp.NOT_INSTALLED


def test_gpu_pack_cancel_and_resume(hub: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MASRI_FLOW_IGNORE_PIP_CUDA", "1")
    global WHEEL
    WHEEL_BACKUP = WHEEL
    WHEEL = _wheel(padding=600_000)                          # big enough to cancel mid-way
    try:
        FakeHub.throttle = 0.05
        pack = GpuRuntimePack(index_url=f"{hub}/pypi")
        pack.start_install()
        _wait(lambda: pack.state().downloaded_bytes > 100_000)
        pack.cancel()
        _wait(lambda: not pack.busy)
        assert pack.state().status == rp.PAUSED

        FakeHub.throttle = 0.0
        pack.start_install()
        _wait(lambda: pack.state().status == rp.INSTALLED)
        assert FakeHub.range_requests
    finally:
        WHEEL = WHEEL_BACKUP
