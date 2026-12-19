"""Make NVIDIA cuBLAS / cuDNN DLLs loadable on Windows before ctranslate2 needs them.

Sources, in order: the GPU runtime pack downloaded on demand (``%LOCALAPPDATA%\\MasriFlow\\
gpu-runtime\\bin``), a PyInstaller bundle, and pip-installed ``nvidia-*-cu12`` packages
(optional ``gpu`` extra for developers).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from masri_flow import paths

_DLL_HANDLES: list[object] = []
_ADDED: set[str] = set()


def runtime_pack_dir() -> Path:
    return paths.local_data_dir() / "gpu-runtime"


def pack_installed() -> bool:
    return (runtime_pack_dir() / "installed.json").is_file() and any((runtime_pack_dir() / "bin").glob("cublas64_*.dll"))


def mark_pack_installed(versions: dict[str, str]) -> None:
    runtime_pack_dir().mkdir(parents=True, exist_ok=True)
    (runtime_pack_dir() / "installed.json").write_text(json.dumps(versions, indent=1), encoding="utf-8")


def pip_cuda_dirs() -> list[Path]:
    """nvidia/*/bin folders from pip packages (ignored when MASRI_FLOW_IGNORE_PIP_CUDA=1)."""
    if os.environ.get("MASRI_FLOW_IGNORE_PIP_CUDA") == "1":
        return []
    roots = [Path(sys.prefix) / "Lib" / "site-packages" / "nvidia",
             Path(sys.base_prefix) / "Lib" / "site-packages" / "nvidia"]
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        roots.insert(0, Path(bundle) / "nvidia")
    found: list[Path] = []
    for root in roots:
        if root.is_dir():
            for folder in root.glob("*/bin"):
                if folder.is_dir() and (any(folder.glob("cublas*.dll")) or any(folder.glob("cudnn*.dll"))):
                    found.append(folder)
    return found


def configure_cuda_dlls() -> list[str]:
    """Register every available CUDA DLL folder (safe to call again after installing the pack)."""
    if sys.platform != "win32":
        return []
    candidates: list[Path] = []
    if pack_installed():
        candidates.append(runtime_pack_dir() / "bin")
    candidates.extend(pip_cuda_dirs())

    added: list[str] = []
    for folder in candidates:
        dir_str = str(folder.resolve())
        if dir_str in _ADDED:
            continue
        _ADDED.add(dir_str)
        try:
            _DLL_HANDLES.append(os.add_dll_directory(dir_str))
        except OSError:
            pass
        os.environ["PATH"] = dir_str + os.pathsep + os.environ.get("PATH", "")
        added.append(dir_str)
    return added


def gpu_runtime_available() -> bool:
    return pack_installed() or bool(pip_cuda_dirs())


def nvidia_gpu_present() -> bool:
    """True when an NVIDIA GPU + driver is visible (does not need the runtime pack)."""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False
