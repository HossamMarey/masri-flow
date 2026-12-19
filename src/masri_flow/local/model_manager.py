"""On-demand speech models: list, download (progress / cancel / resume), select, delete.

Nothing is bundled with the app. Each model lives in ``<models_dir>/<model_id>/``:
``.manifest.json`` (file list + sizes, so status works offline), the model files, ``*.part``
files while downloading, and ``.complete`` once every file is in place.
Models downloaded by older versions into a Hugging Face cache layout are still recognised.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import shutil
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable
from urllib.parse import quote

from masri_flow.config import MODEL_FILE_PATTERNS, MODELS, ModelSpec
from masri_flow.local.downloader import (
    DownloadCancelled,
    DownloadError,
    bytes_on_disk,
    download_file,
    get_json,
)

logger = logging.getLogger(__name__)

HF_ENDPOINT = "https://huggingface.co"
MANIFEST = ".manifest.json"
COMPLETE = ".complete"

# Status values
NOT_DOWNLOADED = "not_downloaded"
DOWNLOADING = "downloading"
PAUSED = "paused"            # partial download on disk, resumable
DOWNLOADED = "downloaded"
ERROR = "error"


@dataclass(frozen=True)
class ModelState:
    status: str
    downloaded_bytes: int = 0
    total_bytes: int = 0
    error: str = ""

    @property
    def fraction(self) -> float:
        return self.downloaded_bytes / self.total_bytes if self.total_bytes else 0.0

    @property
    def is_ready(self) -> bool:
        return self.status == DOWNLOADED


StateListener = Callable[[str, ModelState], None]


class ModelNotDownloaded(RuntimeError):
    pass


class ModelManager:
    """Thread-safe. Listeners are called from download threads (wrap UI updates accordingly)."""

    def __init__(self, models_dir: Callable[[], Path], endpoint: str = HF_ENDPOINT) -> None:
        self._models_dir = models_dir
        self._endpoint = endpoint.rstrip("/")
        self._lock = threading.Lock()
        self._jobs: dict[str, threading.Event] = {}      # model_id -> cancel flag
        self._live: dict[str, ModelState] = {}           # state of running / failed jobs
        self._listeners: list[StateListener] = []

    # ------------------------------------------------------------------ queries

    def add_listener(self, listener: StateListener) -> None:
        self._listeners.append(listener)

    def remove_listener(self, listener: StateListener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def model_dir(self, model_id: str) -> Path:
        return self._models_dir() / model_id

    def state(self, model_id: str) -> ModelState:
        with self._lock:
            live = self._live.get(model_id)
        if live is not None:
            return live
        spec = MODELS[model_id]
        folder = self.model_dir(model_id)
        if (folder / COMPLETE).is_file() or self._legacy_path(spec) is not None:
            total = self._manifest_total(folder)
            return ModelState(DOWNLOADED, total, total)
        manifest = self._read_manifest(folder)
        if manifest:
            total = sum(f["size"] for f in manifest)
            done = sum(bytes_on_disk(folder / f["path"]) for f in manifest)
            if done:
                return ModelState(PAUSED, done, total)
        return ModelState(NOT_DOWNLOADED, 0, spec.size_mb * 1024 * 1024)

    def local_path(self, model_id: str) -> Path | None:
        """Folder to load with faster-whisper, or None when the model is not downloaded."""
        folder = self.model_dir(model_id)
        if (folder / COMPLETE).is_file():
            return folder
        return self._legacy_path(MODELS[model_id])

    def require(self, model_id: str) -> Path:
        path = self.local_path(model_id)
        if path is None:
            raise ModelNotDownloaded(f"{model_id} is not downloaded yet (Settings > Mode > Local)")
        return path

    def is_busy(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._jobs

    # ------------------------------------------------------------------ actions

    def start_download(self, model_id: str) -> bool:
        """Start (or resume) a download in the background. False if already running."""
        with self._lock:
            if model_id in self._jobs:
                return False
            cancel = threading.Event()
            self._jobs[model_id] = cancel
        threading.Thread(target=self._run, args=(model_id, cancel), name=f"download-{model_id}", daemon=True).start()
        return True

    def cancel(self, model_id: str) -> None:
        with self._lock:
            cancel = self._jobs.get(model_id)
        if cancel is not None:
            cancel.set()

    def delete(self, model_id: str) -> None:
        self.cancel(model_id)
        spec = MODELS[model_id]
        shutil.rmtree(self.model_dir(model_id), ignore_errors=True)
        legacy_root = self._models_dir() / ("models--" + spec.repo_id.replace("/", "--"))
        shutil.rmtree(legacy_root, ignore_errors=True)
        with self._lock:
            self._live.pop(model_id, None)
        self._emit(model_id, self.state(model_id))

    # ---------------------------------------------------------------- internals

    def _emit(self, model_id: str, state: ModelState) -> None:
        for listener in list(self._listeners):
            try:
                listener(model_id, state)
            except Exception:
                logger.exception("model listener failed")

    def _set_live(self, model_id: str, state: ModelState | None) -> None:
        with self._lock:
            if state is None:
                self._live.pop(model_id, None)
            else:
                self._live[model_id] = state

    def _run(self, model_id: str, cancel: threading.Event) -> None:
        spec = MODELS[model_id]
        folder = self.model_dir(model_id)
        try:
            manifest = self._read_manifest(folder) or self._fetch_manifest(spec)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            total = sum(f["size"] for f in manifest)
            done_before = {f["path"]: bytes_on_disk(folder / f["path"]) for f in manifest}
            state = ModelState(DOWNLOADING, sum(done_before.values()), total)
            self._set_live(model_id, state)
            self._emit(model_id, state)

            for entry in manifest:
                path = entry["path"]

                def on_bytes(n: int, path: str = path) -> None:
                    done_before[path] = n
                    current = ModelState(DOWNLOADING, sum(done_before.values()), total)
                    self._set_live(model_id, current)
                    self._emit(model_id, current)

                url = f"{self._endpoint}/{spec.repo_id}/resolve/main/{quote(path)}"
                download_file(url, folder / path, entry["size"], on_bytes=on_bytes, cancel=cancel)

            (folder / COMPLETE).write_text("ok", encoding="utf-8")
            self._set_live(model_id, None)
            logger.info("Downloaded model %s (%.0f MB)", model_id, total / 1_048_576)
        except DownloadCancelled:
            self._set_live(model_id, None)
            logger.info("Download of %s paused", model_id)
        except (DownloadError, OSError, KeyError, ValueError) as exc:
            logger.warning("Download of %s failed: %s", model_id, exc)
            self._set_live(model_id, replace(self.state_on_disk(model_id), status=ERROR, error=str(exc)))
        finally:
            with self._lock:
                self._jobs.pop(model_id, None)
            self._emit(model_id, self.state(model_id))

    def state_on_disk(self, model_id: str) -> ModelState:
        with self._lock:
            live = self._live.pop(model_id, None)
        try:
            return self.state(model_id)
        finally:
            if live is not None:
                self._set_live(model_id, live)

    def _fetch_manifest(self, spec: ModelSpec) -> list[dict]:
        listing = get_json(f"{self._endpoint}/api/models/{spec.repo_id}/tree/main")
        if not isinstance(listing, list):
            raise DownloadError("unexpected file listing from the model hub")
        files = [
            {"path": item["path"], "size": int(item.get("size") or 0)}
            for item in listing
            if item.get("type") == "file"
            and any(fnmatch.fnmatch(item["path"], pattern) for pattern in MODEL_FILE_PATTERNS)
        ]
        names = {f["path"] for f in files}
        if "model.bin" not in names or "config.json" not in names:
            raise DownloadError(f"{spec.repo_id} does not look like a faster-whisper model")
        return files

    @staticmethod
    def _read_manifest(folder: Path) -> list[dict]:
        try:
            data = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _manifest_total(self, folder: Path) -> int:
        return sum(f["size"] for f in self._read_manifest(folder))

    def _legacy_path(self, spec: ModelSpec) -> Path | None:
        """Hugging Face cache layout used by v0.1/v0.2: models--org--name/snapshots/<rev>/."""
        snapshots = self._models_dir() / ("models--" + spec.repo_id.replace("/", "--")) / "snapshots"
        if not snapshots.is_dir():
            return None
        for snapshot in sorted(snapshots.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if (snapshot / "model.bin").exists() and (snapshot / "config.json").exists():
                return snapshot
        return None
