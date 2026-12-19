"""Where Masri Flow keeps things, for both a source checkout and the packaged (PyInstaller) app.

User data never lives next to the code: settings go to ``%APPDATA%\\MasriFlow`` and downloaded
speech models to ``%LOCALAPPDATA%\\MasriFlow\\models`` (changeable in Settings). Set the
``MASRI_FLOW_HOME`` environment variable to relocate all of it (used by the tests).
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from masri_flow import __version__

APP_NAME = "MasriFlow"
APP_DISPLAY_NAME = "Masri Flow"
APP_VERSION = __version__

FROZEN: bool = bool(getattr(sys, "frozen", False))


def resource_dir() -> Path:
    """Folder holding bundled read-only files (sidecar, bundled Node)."""
    if FROZEN:
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[2]


def source_dir() -> Path:
    """Project root of a source checkout (only meaningful when not frozen)."""
    return Path(__file__).resolve().parents[2]


def _home_override() -> Path | None:
    value = os.environ.get("MASRI_FLOW_HOME", "").strip()
    return Path(value) if value else None


def app_data_dir() -> Path:
    """Settings and logs."""
    override = _home_override()
    base = override / "config" if override else Path(os.environ.get("APPDATA", Path.home())) / APP_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base


def local_data_dir() -> Path:
    """Large, re-creatable data such as downloaded models."""
    override = _home_override()
    base = override / "local" if override else Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base


def default_models_dir() -> Path:
    return local_data_dir() / "models"


def logs_dir() -> Path:
    path = app_data_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sidecar_dir() -> Path:
    return resource_dir() / "llm-sidecar"


def node_executable() -> str | None:
    """Bundled Node.js when packaged, otherwise whatever is on PATH."""
    bundled = resource_dir() / "node" / "node.exe"
    if bundled.is_file():
        return str(bundled)
    return shutil.which("node")


def executable_for_autostart() -> str | None:
    """Command Windows should run at login; only available for the packaged app."""
    return sys.executable if FROZEN else None
