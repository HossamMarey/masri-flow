"""Start-with-Windows behaviour, the settings upgrade, and release/installer consistency."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest

import masri_flow
from masri_flow import autostart, config, paths
from masri_flow.config import AppSettings

ROOT = Path(__file__).resolve().parents[1]


def _write(raw: dict) -> None:
    config.settings_path().write_text(json.dumps(raw), encoding="utf-8")


# ------------------------------------------------------------------ start with Windows


def test_start_with_windows_is_on_by_default() -> None:
    assert AppSettings().start_with_windows is True


def test_old_settings_get_start_with_windows_switched_on_once() -> None:
    _write({"start_with_windows": False, "hotkey": "ctrl_l"})  # written by v0.3, no settings_version
    loaded = config.load_settings()
    assert loaded.start_with_windows is True
    on_disk = json.loads(config.settings_path().read_text(encoding="utf-8"))
    assert on_disk["settings_version"] == config.SETTINGS_VERSION
    assert on_disk["start_with_windows"] is True


def test_turning_it_off_later_is_respected() -> None:
    _write({"start_with_windows": False, "settings_version": config.SETTINGS_VERSION})
    assert config.load_settings().start_with_windows is False


class _FakeRunKey:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
        self.value = value
        self.writes = 0
        monkeypatch.setattr(autostart, "registered_command", lambda: self.value)
        monkeypatch.setattr(autostart, "launch_command", lambda: '"C:\\Apps\\MasriFlow.exe"')
        monkeypatch.setattr(autostart, "set_enabled", self._set)

    def _set(self, enabled: bool) -> bool:
        self.writes += 1
        self.value = autostart.launch_command() if enabled else None
        return True


def test_sync_registers_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    key = _FakeRunKey(monkeypatch, None)
    assert autostart.sync(True)
    assert key.value == '"C:\\Apps\\MasriFlow.exe"'


def test_sync_repoints_a_stale_entry_after_a_move(monkeypatch: pytest.MonkeyPatch) -> None:
    key = _FakeRunKey(monkeypatch, '"D:\\Old\\MasriFlow.exe"')
    assert autostart.sync(True)
    assert key.value == '"C:\\Apps\\MasriFlow.exe"'


def test_sync_leaves_a_correct_entry_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    key = _FakeRunKey(monkeypatch, '"C:\\Apps\\MasriFlow.exe"')
    assert autostart.sync(True)
    assert key.writes == 0


def test_sync_removes_the_entry_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    key = _FakeRunKey(monkeypatch, '"C:\\Apps\\MasriFlow.exe"')
    assert autostart.sync(False)
    assert key.value is None
    _FakeRunKey(monkeypatch, None)
    assert autostart.sync(False)


# ------------------------------------------------------------------ release consistency


def test_version_has_a_single_source() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" in pyproject["project"]["dynamic"]
    assert pyproject["tool"]["hatch"]["version"]["path"] == "src/masri_flow/__init__.py"
    assert paths.APP_VERSION == masri_flow.__version__
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?", masri_flow.__version__)


def test_installer_matches_the_app() -> None:
    raw = (ROOT / "packaging/installer.iss").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "keep the BOM so Inno Setup reads any non-ASCII text as UTF-8"
    iss = raw.decode("utf-8-sig")
    # Setup/Uninstall detect a running app through the same mutex the app holds.
    assert f"AppMutex=Local\\{paths.APP_NAME}-single-instance" in iss
    # Uninstall removes the same Run value the app writes.
    assert f"'{autostart.VALUE_NAME}'" in iss and autostart.RUN_KEY in iss
    assert "PrivilegesRequired=lowest" in iss  # HKCU Run key and per-user folders
