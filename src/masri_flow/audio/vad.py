"""Silence trimming before upload, using the Silero VAD model that ships with faster-whisper.

faster-whisper bundles Silero VAD as an ONNX model and runs it on onnxruntime (CPU), so this
needs no torch and no extra download. Cloud APIs bill audio by duration, so every second of
silence removed here is a second not paid for.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import numpy as np

from masri_flow.audio.capture import SAMPLE_RATE

logger = logging.getLogger(__name__)

# Speech shorter than this in total is treated as "nothing said" (taps, clicks, breaths).
MIN_SPEECH_SEC = 0.3

_lock = threading.Lock()  # the shared ONNX session is not guaranteed thread-safe


@dataclass(frozen=True)
class TrimResult:
    audio: np.ndarray
    original_sec: float
    speech_sec: float  # duration after trimming (speech + the short pauses kept between it)

    @property
    def has_speech(self) -> bool:
        return self.audio.size > 0

    @property
    def removed_sec(self) -> float:
        return max(0.0, self.original_sec - self.speech_sec)


def trim_silence(
    audio: np.ndarray,
    speech_pad_ms: int = 200,
    max_pause_sec: float = 0.35,
    threshold: float = 0.5,
) -> TrimResult:
    """Keep the speech, shorten every pause to at most ``max_pause_sec``.

    Pauses are shortened rather than removed so sentence boundaries survive (the model uses
    them for punctuation). Returns empty audio when there is no real speech at all.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    original_sec = audio.size / SAMPLE_RATE
    if audio.size == 0:
        return TrimResult(audio, 0.0, 0.0)

    options = VadOptions(
        threshold=threshold,
        min_speech_duration_ms=120,
        min_silence_duration_ms=int(max_pause_sec * 1000),
        speech_pad_ms=speech_pad_ms,
    )
    with _lock:
        segments = get_speech_timestamps(audio, options, sampling_rate=SAMPLE_RATE)

    speech_samples = sum(seg["end"] - seg["start"] for seg in segments)
    if speech_samples / SAMPLE_RATE < MIN_SPEECH_SEC:
        return TrimResult(np.empty(0, dtype=np.float32), original_sec, 0.0)

    max_gap = int(max_pause_sec * SAMPLE_RATE)
    pieces: list[np.ndarray] = []
    previous_end: int | None = None
    for seg in segments:
        start, end = int(seg["start"]), int(seg["end"])
        if previous_end is not None:
            gap = start - previous_end
            if gap > 0:
                # keep the real (quiet) audio of short gaps; shorten long ones
                pieces.append(audio[previous_end : previous_end + min(gap, max_gap)])
        pieces.append(audio[start:end])
        previous_end = end
    trimmed = np.concatenate(pieces).astype(np.float32, copy=False)
    return TrimResult(trimmed, original_sec, trimmed.size / SAMPLE_RATE)
