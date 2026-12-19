"""Low-latency microphone audio capture (16 kHz mono float32) with pause-aware chunking."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
CHANNELS = 1

# RMS below this is treated as silence when looking for a pause to cut at.
SILENCE_RMS = 0.012


@dataclass(frozen=True)
class ChunkingConfig:
    """When to cut a long recording so it can be transcribed while the user keeps talking."""

    enabled: bool = True
    min_sec: float = 5.0        # only look for a cut point once the chunk is this long
    silence_sec: float = 0.45   # pause length that triggers the cut
    max_sec: float = 25.0       # force a cut even without a pause


class AudioRecorder:
    """Captures microphone audio into float32 numpy arrays.

    With chunking enabled, once the current chunk is at least ``min_sec`` long and the
    speaker pauses for ``silence_sec``, the chunk is handed to ``on_chunk`` and a fresh
    chunk starts immediately, so recording never stops.
    """

    def __init__(
        self,
        on_level: Callable[[float], None] | None = None,
        on_chunk: Callable[[np.ndarray], None] | None = None,
        chunking: ChunkingConfig | None = None,
    ) -> None:
        self._on_level = on_level
        self._on_chunk = on_chunk
        self._chunking = chunking or ChunkingConfig(enabled=False)
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None
        self._recording = False
        self._chunk_samples = 0
        self._speech_samples = 0
        self._trailing_silence = 0

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def configure(
        self,
        on_chunk: Callable[[np.ndarray], None] | None,
        chunking: ChunkingConfig,
    ) -> None:
        """Set the chunk callback / thresholds for the next recording."""
        with self._lock:
            self._on_chunk = on_chunk
            self._chunking = chunking

    def start(self) -> bool:
        with self._lock:
            if self._recording:
                return False
            self._reset_chunk()
            self._stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                blocksize=512,
                callback=self._callback,
            )
            self._stream.start()
            self._recording = True
            return True

    def stop(self) -> np.ndarray:
        """Stop recording and return the audio of the final (not yet emitted) chunk."""
        with self._lock:
            if not self._recording:
                return np.empty(0, dtype=np.float32)
            self._recording = False
            stream = self._stream
            self._stream = None

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

        with self._lock:
            if not self._chunks:
                return np.empty(0, dtype=np.float32)
            audio = np.concatenate(self._chunks, axis=0).reshape(-1)
            self._reset_chunk()
            return audio

    def _reset_chunk(self) -> None:
        self._chunks = []
        self._chunk_samples = 0
        self._speech_samples = 0
        self._trailing_silence = 0

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        del time_info, status
        chunk = indata.copy()
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        emit: np.ndarray | None = None
        on_chunk: Callable[[np.ndarray], None] | None = None

        with self._lock:
            if not self._recording:
                return
            self._chunks.append(chunk)
            self._chunk_samples += frames

            if rms >= SILENCE_RMS:
                self._speech_samples += frames
                self._trailing_silence = 0
            else:
                self._trailing_silence += frames

            cfg = self._chunking
            if cfg.enabled and self._on_chunk is not None:
                chunk_sec = self._chunk_samples / SAMPLE_RATE
                silence_sec = self._trailing_silence / SAMPLE_RATE
                has_speech = self._speech_samples > SAMPLE_RATE * 0.3
                pause_cut = (
                    chunk_sec >= cfg.min_sec and silence_sec >= cfg.silence_sec and has_speech
                )
                forced_cut = chunk_sec >= cfg.max_sec
                if pause_cut or forced_cut:
                    emit = np.concatenate(self._chunks, axis=0).reshape(-1)
                    on_chunk = self._on_chunk
                    self._reset_chunk()

        if emit is not None and on_chunk is not None:
            on_chunk(emit)

        if self._on_level is not None:
            self._on_level(min(1.0, rms * 12.0))
