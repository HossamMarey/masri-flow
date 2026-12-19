"""GPU runtime pack: the NVIDIA cuBLAS / cuDNN DLLs that faster-whisper needs for CUDA.

They are ~1.8 GB on disk, so they are not part of the app. When the user picks GPU in Local
mode, the official NVIDIA wheels are downloaded from PyPI (resumable, cancellable) and only
the needed DLLs are extracted into ``%LOCALAPPDATA%\\MasriFlow\\gpu-runtime``.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import shutil
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from masri_flow import paths
from masri_flow.local import cuda_setup
from masri_flow.local.downloader import (
    DownloadCancelled,
    DownloadError,
    bytes_on_disk,
    download_file,
    get_json,
)

logger = logging.getLogger(__name__)

PYPI = "https://pypi.org/pypi"


@dataclass(frozen=True)
class Package:
    name: str
    version: str
    dll_patterns: tuple[str, ...]  # matched against the file name of members under nvidia/*/bin/


# Versions known to work with ctranslate2 4.x (CUDA 12 + cuDNN 9).
PACKAGES: tuple[Package, ...] = (
    Package("nvidia-cublas-cu12", "12.9.2.10", ("cublas64_*.dll", "cublasLt64_*.dll")),
    Package("nvidia-cudnn-cu12", "9.29.0.40", ("cudnn*64_*.dll",)),
)

NOT_INSTALLED = "not_installed"
DOWNLOADING = "downloading"
EXTRACTING = "extracting"
PAUSED = "paused"
INSTALLED = "installed"
ERROR = "error"


@dataclass(frozen=True)
class PackState:
    status: str
    downloaded_bytes: int = 0
    total_bytes: int = 0
    error: str = ""
    source: str = ""  # "pack" | "pip" when installed

    @property
    def fraction(self) -> float:
        return self.downloaded_bytes / self.total_bytes if self.total_bytes else 0.0


Listener = Callable[[PackState], None]


def pack_dir() -> Path:
    return cuda_setup.runtime_pack_dir()


class GpuRuntimePack:
    def __init__(self, index_url: str = PYPI) -> None:
        self._index = index_url.rstrip("/")
        self._lock = threading.Lock()
        self._cancel: threading.Event | None = None
        self._live: PackState | None = None
        self._listeners: list[Listener] = []

    def add_listener(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def remove_listener(self, listener: Listener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    # ------------------------------------------------------------------ status

    def state(self) -> PackState:
        with self._lock:
            if self._live is not None:
                return self._live
        if cuda_setup.pack_installed():
            return PackState(INSTALLED, source="pack")
        if cuda_setup.pip_cuda_dirs():
            return PackState(INSTALLED, source="pip")
        manifest = self._read_manifest()
        if manifest:
            done = sum(bytes_on_disk(self._wheel_path(w["filename"])) for w in manifest)
            total = sum(w["size"] for w in manifest)
            if done:
                return PackState(PAUSED, done, total)
            return PackState(NOT_INSTALLED, 0, total)
        return PackState(NOT_INSTALLED)

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._cancel is not None

    # ----------------------------------------------------------------- actions

    def start_install(self) -> bool:
        with self._lock:
            if self._cancel is not None:
                return False
            self._cancel = threading.Event()
            cancel = self._cancel
        threading.Thread(target=self._run, args=(cancel,), name="gpu-runtime", daemon=True).start()
        return True

    def cancel(self) -> None:
        with self._lock:
            if self._cancel is not None:
                self._cancel.set()

    def remove(self) -> None:
        self.cancel()
        shutil.rmtree(pack_dir(), ignore_errors=True)
        self._emit(self.state())

    # --------------------------------------------------------------- internals

    def _emit(self, state: PackState) -> None:
        for listener in list(self._listeners):
            try:
                listener(state)
            except Exception:
                logger.exception("runtime-pack listener failed")

    def _set_live(self, state: PackState | None) -> None:
        with self._lock:
            self._live = state
        if state is not None:
            self._emit(state)

    def _downloads_dir(self) -> Path:
        return pack_dir() / "_downloads"

    def _wheel_path(self, filename: str) -> Path:
        return self._downloads_dir() / filename

    def _read_manifest(self) -> list[dict]:
        try:
            data = json.loads((self._downloads_dir() / "manifest.json").read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _resolve_wheels(self) -> list[dict]:
        wheels = []
        for package in PACKAGES:
            info = get_json(f"{self._index}/{package.name}/{package.version}/json")
            urls = info.get("urls", []) if isinstance(info, dict) else []
            match = next((u for u in urls if str(u.get("filename", "")).endswith("win_amd64.whl")), None)
            if match is None:
                raise DownloadError(f"no Windows build of {package.name} {package.version} on PyPI")
            wheels.append({"package": package.name, "filename": match["filename"],
                           "url": match["url"], "size": int(match["size"])})
        return wheels

    def _run(self, cancel: threading.Event) -> None:
        try:
            manifest = self._read_manifest() or self._resolve_wheels()
            self._downloads_dir().mkdir(parents=True, exist_ok=True)
            (self._downloads_dir() / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            total = sum(w["size"] for w in manifest)
            done = {w["filename"]: bytes_on_disk(self._wheel_path(w["filename"])) for w in manifest}
            self._set_live(PackState(DOWNLOADING, sum(done.values()), total))

            for wheel in manifest:
                def on_bytes(n: int, name: str = wheel["filename"]) -> None:
                    done[name] = n
                    self._set_live(PackState(DOWNLOADING, sum(done.values()), total))

                download_file(wheel["url"], self._wheel_path(wheel["filename"]), wheel["size"],
                              on_bytes=on_bytes, cancel=cancel, timeout=60)

            self._set_live(PackState(EXTRACTING, total, total))
            for wheel in manifest:
                package = next(p for p in PACKAGES if p.name == wheel["package"])
                self._extract(self._wheel_path(wheel["filename"]), package)
            versions = {p.name: p.version for p in PACKAGES}
            cuda_setup.mark_pack_installed(versions)
            shutil.rmtree(self._downloads_dir(), ignore_errors=True)
            cuda_setup.configure_cuda_dlls()  # make the new DLLs loadable right away
            logger.info("GPU runtime pack installed in %s", pack_dir())
            self._set_live(None)
        except DownloadCancelled:
            logger.info("GPU runtime download paused")
            self._set_live(None)
        except (DownloadError, OSError, zipfile.BadZipFile, KeyError, ValueError) as exc:
            logger.warning("GPU runtime install failed: %s", exc)
            on_disk = self._disk_state()
            self._set_live(PackState(ERROR, on_disk.downloaded_bytes, on_disk.total_bytes, str(exc)))
        finally:
            with self._lock:
                self._cancel = None
            self._emit(self.state())

    def _disk_state(self) -> PackState:
        with self._lock:
            live, self._live = self._live, None
        try:
            return self.state()
        finally:
            with self._lock:
                self._live = live

    @staticmethod
    def _extract(wheel: Path, package: Package) -> None:
        target = pack_dir() / "bin"
        target.mkdir(parents=True, exist_ok=True)
        extracted = 0
        with zipfile.ZipFile(wheel) as archive:
            for member in archive.infolist():
                parts = member.filename.split("/")
                if len(parts) != 4 or parts[0] != "nvidia" or parts[2] != "bin":
                    continue
                name = parts[3]
                if not any(fnmatch.fnmatch(name, pattern) for pattern in package.dll_patterns):
                    continue
                with archive.open(member) as src, open(target / name, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                extracted += 1
        if not extracted:
            raise DownloadError(f"{wheel.name} contained no matching DLLs")


def import_existing(source_root: Path) -> int:
    """Copy the needed DLLs from an existing pip install (``site-packages/nvidia``) into the pack.

    Used once when moving a development environment off the pip CUDA packages.
    """
    target = pack_dir() / "bin"
    target.mkdir(parents=True, exist_ok=True)
    copied = 0
    for package in PACKAGES:
        for dll in source_root.glob("*/bin/*.dll"):
            if any(fnmatch.fnmatch(dll.name, pattern) for pattern in package.dll_patterns):
                shutil.copy2(dll, target / dll.name)
                copied += 1
    if copied:
        cuda_setup.mark_pack_installed({p.name: p.version for p in PACKAGES})
    return copied
