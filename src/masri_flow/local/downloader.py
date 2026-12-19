"""Resumable, cancellable HTTP downloads (used for speech models and the GPU runtime pack).

Partial data is kept in ``<name>.part``; the next attempt continues with an HTTP Range request.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from masri_flow import paths

USER_AGENT = f"{paths.APP_NAME}/{paths.APP_VERSION}"
CHUNK = 256 * 1024


class DownloadCancelled(Exception):
    pass


class DownloadError(RuntimeError):
    pass


def part_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".part")


def bytes_on_disk(dest: Path) -> int:
    """Bytes already downloaded for ``dest`` (complete file or partial)."""
    if dest.is_file():
        return dest.stat().st_size
    part = part_path(dest)
    return part.stat().st_size if part.is_file() else 0


def get_json(url: str, timeout: float = 20.0) -> object:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise DownloadError(f"HTTP {exc.code} for {url}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise DownloadError(f"could not reach {url}: {exc}") from exc


def download_file(
    url: str,
    dest: Path,
    expected_size: int | None,
    on_bytes: Callable[[int], None] | None = None,
    cancel: threading.Event | None = None,
    timeout: float = 30.0,
) -> None:
    """Download ``url`` to ``dest``, resuming a previous ``.part`` file when possible.

    ``on_bytes`` receives the running total of bytes on disk for this file.
    Raises DownloadCancelled (partial data kept) or DownloadError.
    """
    if dest.is_file() and (expected_size is None or dest.stat().st_size == expected_size):
        if on_bytes:
            on_bytes(dest.stat().st_size)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = part_path(dest)
    have = part.stat().st_size if part.is_file() else 0
    if expected_size is not None and have > expected_size:
        part.unlink()
        have = 0
    if expected_size is not None and have == expected_size:
        part.replace(dest)
        if on_bytes:
            on_bytes(have)
        return

    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if have and response.status != 206:
                have = 0  # server ignored the Range header: start over
            mode = "ab" if have else "wb"
            if on_bytes:
                on_bytes(have)
            with open(part, mode) as out:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise DownloadCancelled()
                    block = response.read(CHUNK)
                    if not block:
                        break
                    out.write(block)
                    have += len(block)
                    if on_bytes:
                        on_bytes(have)
    except DownloadCancelled:
        raise
    except urllib.error.HTTPError as exc:
        raise DownloadError(f"HTTP {exc.code} while downloading {dest.name}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DownloadError(f"download of {dest.name} interrupted: {exc}") from exc

    if expected_size is not None and have != expected_size:
        raise DownloadError(f"{dest.name}: got {have} of {expected_size} bytes (will resume)")
    part.replace(dest)
