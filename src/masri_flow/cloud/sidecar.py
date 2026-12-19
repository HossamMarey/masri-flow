"""Manages the Node sidecar (Vercel AI SDK gateway) shared by AI cleanup and cloud speech-to-text."""

from __future__ import annotations

import json
import logging
import os
import secrets
import subprocess
import threading
import urllib.error
import urllib.request

from masri_flow import paths

logger = logging.getLogger(__name__)


class SidecarError(RuntimeError):
    pass


class SidecarClient:
    """Starts ``llm-sidecar/server.mjs`` on demand and posts JSON to it on 127.0.0.1."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._port: int | None = None
        self._token = secrets.token_hex(16)

    def warm_up(self) -> None:
        self.ensure_started()

    def post(self, path: str, payload: dict, timeout: float) -> dict:
        port = self.ensure_started()
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json", "x-masri-token": self._token},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = json.loads(exc.read().decode("utf-8")).get("error", "")
            except Exception:
                pass
            raise SidecarError(detail or f"sidecar HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise SidecarError(f"sidecar request failed: {exc}") from exc

    def ensure_started(self) -> int:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._port:
                return self._port

            node = paths.node_executable()
            sidecar_dir = paths.sidecar_dir()
            script = sidecar_dir / "server.mjs"
            if node is None:
                raise SidecarError("Node.js not found (install it from nodejs.org)")
            if not script.is_file():
                raise SidecarError(f"sidecar script missing: {script}")
            if not (sidecar_dir / "node_modules").is_dir() and not paths.FROZEN:
                raise SidecarError("run `npm install` inside llm-sidecar first")

            env = os.environ.copy()
            env["MASRI_SIDECAR_TOKEN"] = self._token
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            log_path = paths.logs_dir() / "sidecar.log"
            log_file = open(log_path, "a", encoding="utf-8")  # noqa: SIM115 - owned by child
            try:
                proc = subprocess.Popen(
                    [node, str(script)],
                    cwd=sidecar_dir,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log_file,
                    text=True,
                    encoding="utf-8",
                    creationflags=creationflags,
                )
            finally:
                log_file.close()

            port = self._read_port(proc, log_path.name)
            self._proc, self._port = proc, port
            logger.info("AI sidecar listening on 127.0.0.1:%d", port)
            return port

    def close(self) -> None:
        with self._lock:
            proc, self._proc, self._port = self._proc, None, None
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.close()  # sidecar exits when stdin closes
                proc.wait(timeout=2)
            except Exception:
                proc.kill()

    @staticmethod
    def _read_port(proc: subprocess.Popen[str], log_name: str) -> int:
        result: list[int] = []

        def reader() -> None:
            try:
                assert proc.stdout is not None
                line = proc.stdout.readline()
                result.append(int(json.loads(line)["port"]))
            except Exception:
                pass

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        thread.join(timeout=10)
        if not result:
            proc.kill()
            raise SidecarError(f"sidecar failed to start (see {log_name})")
        return result[0]
