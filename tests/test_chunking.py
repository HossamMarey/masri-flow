"""Pause-aware chunking of long recordings in AudioRecorder."""

from __future__ import annotations

import numpy as np

from masri_flow.audio import SAMPLE_RATE, AudioRecorder, ChunkingConfig

BLOCK = 512


def _feed(rec: AudioRecorder, seconds: float, amplitude: float) -> None:
    """Push synthetic mic audio through the recorder's real callback, block by block."""
    total = int(seconds * SAMPLE_RATE)
    t = 0
    while t < total:
        n = min(BLOCK, total - t)
        tone = amplitude * np.sin(2 * np.pi * 220 * (np.arange(n) + t) / SAMPLE_RATE)
        rec._callback(tone.astype(np.float32).reshape(-1, 1), n, None, None)  # noqa: SLF001
        t += n


def _recorder(emitted: list[np.ndarray], **cfg: float) -> AudioRecorder:
    rec = AudioRecorder(on_chunk=emitted.append, chunking=ChunkingConfig(enabled=True, **cfg))
    rec._recording = True  # noqa: SLF001 - skip opening a real input stream
    return rec


def test_cuts_at_pause_after_min_length_and_keeps_recording() -> None:
    emitted: list[np.ndarray] = []
    rec = _recorder(emitted)

    _feed(rec, 6.0, 0.2)   # speech past the 5s threshold
    assert emitted == []   # no pause yet, nothing is cut
    _feed(rec, 0.6, 0.0)   # the pause
    assert len(emitted) == 1
    assert 6.0 <= emitted[0].size / SAMPLE_RATE <= 6.7

    _feed(rec, 2.0, 0.2)   # user keeps talking into a fresh chunk
    tail = rec.stop()
    # 2s of speech plus the rest of the pause that followed the cut (0.6s - 0.45s).
    assert 2.0 <= tail.size / SAMPLE_RATE <= 2.3


def test_short_pause_before_min_length_does_not_cut() -> None:
    emitted: list[np.ndarray] = []
    rec = _recorder(emitted)
    _feed(rec, 3.0, 0.2)
    _feed(rec, 1.0, 0.0)
    _feed(rec, 1.0, 0.2)
    assert emitted == []


def test_forced_cut_without_any_pause() -> None:
    emitted: list[np.ndarray] = []
    rec = _recorder(emitted, max_sec=10.0)
    _feed(rec, 10.5, 0.2)
    assert len(emitted) == 1
    assert emitted[0].size / SAMPLE_RATE >= 10.0


def test_pure_silence_is_never_emitted() -> None:
    emitted: list[np.ndarray] = []
    rec = _recorder(emitted)
    _feed(rec, 8.0, 0.0)
    assert emitted == []


def test_disabled_chunking_emits_nothing() -> None:
    emitted: list[np.ndarray] = []
    rec = AudioRecorder(on_chunk=emitted.append, chunking=ChunkingConfig(enabled=False))
    rec._recording = True  # noqa: SLF001
    _feed(rec, 6.0, 0.2)
    _feed(rec, 1.0, 0.0)
    assert emitted == []
    assert rec.stop().size / SAMPLE_RATE >= 7.0
