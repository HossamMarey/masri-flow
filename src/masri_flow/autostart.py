"""Start Masri Flow at Windows login (HKCU Run key, no admin rights needed)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from masri_flow import paths

logger = logging.getLogger(__name__)

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
VALUE_NAME = paths.APP_NAME


def launch_command() -> str | None:
    """Command line Windows should run at login."""
    exe = paths.executable_for_autostart()
    if exe:
        return f'"{exe}"'
    # Source checkout: run the package with the console-less interpreter of this venv.
    python = Path(sys.executable)
    pythonw = python.with_name("pythonw.exe")
    interpreter = pythonw if pythonw.is_file() else python
    return f'"{interpreter}" -m masri_flow.app'


def registered_command() -> str | None:
    """The command currently in the Run key, or None when start-at-login is off."""
    if sys.platform != "win32":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            value, _ = winreg.QueryValueEx(key, VALUE_NAME)
            return str(value)
    except OSError:
        return None


def is_enabled() -> bool:
    return registered_command() is not None


def sync(enabled: bool) -> bool:
    """Make the Run key match the setting, and point it at this copy of the app.

    Rewriting the command on every launch keeps it valid after an update or a move to a
    different install folder. Returns True when nothing had to change or the update worked.
    """
    current = registered_command()
    if enabled:
        if current == launch_command():
            return True
        return set_enabled(True)
    if current is None:
        return True
    return set_enabled(False)


def set_enabled(enabled: bool) -> bool:
    """Add or remove the Run entry. Returns True on success."""
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                command = launch_command()
                if not command:
                    return False
                winreg.SetValueEx(key, VALUE_NAME, 0, winreg.REG_SZ, command)
            else:
                try:
                    winreg.DeleteValue(key, VALUE_NAME)
                except FileNotFoundError:
                    pass
        return True
    except OSError as exc:
        logger.warning("Could not update start-with-Windows: %s", exc)
        return False
