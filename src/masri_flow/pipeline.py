"""One dictation = one session: chunks are processed while the user keeps talking, then joined
in order the moment they release the key. Works the same for every processing mode."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from masri_flow.audio import SAMPLE_RATE
from masri_flow.modes.base import DictationMode

logger = logging.getLogger(__name__)

MIN_CHUNK_SEC = 0.25  # ignore accidental taps / sliver chunks


@dataclass
class ChunkResult:
    index: int
    raw_text: str
    text: str
    audio_sec: float
    asr_sec: float = 0.0
    refine_sec: float = 0.0
    used_llm: bool = False
    error: str = ""
    detail: str = ""


@dataclass
class SessionResult:
    text: str
    raw_text: str
    chunks: list[ChunkResult]
    model_id: str
    device_used: str

    @property
    def audio_sec(self) -> float:
        return sum(c.audio_sec for c in self.chunks)

    @property
    def used_llm(self) -> bool:
        return any(c.used_llm for c in self.chunks)

    @property
    def errors(self) -> list[str]:
        return [c.error for c in self.chunks if c.error and not c.text]


class DictationSession:
    """Speech stage runs on one serial worker (one GPU, and each chunk gets the previous chunk's
    text as context); the optional text-enhancement stage of chunk N overlaps chunk N+1."""

    def __init__(self, mode: DictationMode, asr_pool: ThreadPoolExecutor, refine_pool: ThreadPoolExecutor) -> None:
        self._mode = mode
        self._enhancer = mode.enhancer
        self._asr_pool = asr_pool
        self._refine_pool = refine_pool
        self._lock = threading.Lock()
        self._futures: list[Future[ChunkResult]] = []
        self._raw: dict[int, str] = {}

    @property
    def chunk_count(self) -> int:
        with self._lock:
            return len(self._futures)

    def add_chunk(self, audio: np.ndarray) -> bool:
        """Queue a chunk. Returns False when it was too short to bother with."""
        if audio.size / SAMPLE_RATE < MIN_CHUNK_SEC:
            return False
        with self._lock:
            index = len(self._futures)
            future: Future[ChunkResult] = Future()
            self._futures.append(future)
        self._asr_pool.submit(self._run_speech, index, audio, future)
        logger.info("Chunk %d queued (%.1fs of audio)", index + 1, audio.size / SAMPLE_RATE)
        return True

    def finish(self) -> SessionResult:
        """Block until every chunk is done and join them in spoken order."""
        with self._lock:
            futures = list(self._futures)
        chunks = [f.result() for f in futures]
        return SessionResult(
            text=" ".join(c.text for c in chunks if c.text).strip(),
            raw_text=" ".join(c.raw_text for c in chunks if c.raw_text).strip(),
            chunks=chunks,
            model_id=self._mode.label(),
            device_used=self._mode.device(),
        )

    # ---------------------------------------------------------------- workers

    def _run_speech(self, index: int, audio: np.ndarray, future: Future[ChunkResult]) -> None:
        audio_sec = audio.size / SAMPLE_RATE
        with self._lock:
            previous = self._raw.get(index - 1, "")
        try:
            result = self._mode.transcribe(audio, previous)
        except Exception as exc:  # keep the other chunks alive
            logger.warning("Speech stage failed for chunk %d: %s", index + 1, exc)
            future.set_result(ChunkResult(index, "", "", audio_sec, error=str(exc)))
            return

        raw = result.text.strip()
        with self._lock:
            self._raw[index] = raw
        base = ChunkResult(index, raw, raw, audio_sec, asr_sec=result.elapsed_sec, detail=result.detail)
        if not raw or self._enhancer is None or not self._enhancer.enabled:
            future.set_result(base)
            return
        self._refine_pool.submit(self._run_enhance, base, previous, future)

    def _run_enhance(self, base: ChunkResult, previous: str, future: Future[ChunkResult]) -> None:
        try:
            assert self._enhancer is not None
            refined = self._enhancer.refine(base.raw_text, previous)
            base.text = refined.text
            base.refine_sec = refined.elapsed_sec
            base.used_llm = refined.used_llm
            base.error = refined.error
        except Exception as exc:  # refine() never raises, but never block the paste
            logger.exception("Enhancer crashed for chunk %d", base.index + 1)
            base.error = str(exc)
        future.set_result(base)
