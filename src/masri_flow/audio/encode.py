"""In-memory speech compression with PyAV (FFmpeg) before uploading audio to a cloud API.

Ogg/Opus at 24 kbps mono 16 kHz is ~3 KB per second of speech (raw 16-bit PCM is 32 KB/s).
MP3 at 32 kbps is the fallback for APIs that refuse Opus; it is on Gemini's documented list.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import av
import numpy as np

from masri_flow.audio.capture import SAMPLE_RATE

# codec id -> (container format, encoder, bit rate, MIME type sent to the API)
CODECS: dict[str, tuple[str, str, int, str]] = {
    "opus": ("ogg", "libopus", 24_000, "audio/ogg"),
    "mp3": ("mp3", "libmp3lame", 32_000, "audio/mp3"),
    "wav": ("wav", "pcm_s16le", 256_000, "audio/wav"),  # uncompressed, for debugging only
}


@dataclass(frozen=True)
class EncodedAudio:
    data: bytes
    mime_type: str
    codec: str
    duration_sec: float


def encode(audio: np.ndarray, codec: str = "opus") -> EncodedAudio:
    """Encode 16 kHz mono float32 audio. Raises ValueError for unknown codecs."""
    if codec not in CODECS:
        raise ValueError(f"unknown codec {codec!r}")
    fmt, encoder, bit_rate, mime = CODECS[codec]
    samples = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = (samples * 32767.0).astype(np.int16)

    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format=fmt) as container:
        stream = container.add_stream(encoder, rate=SAMPLE_RATE)
        cctx = stream.codec_context
        cctx.layout = "mono"
        if codec != "wav":
            cctx.bit_rate = bit_rate
        if codec == "opus":
            cctx.options = {"application": "voip"}  # tuned for speech
        frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = SAMPLE_RATE
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):  # flush
            container.mux(packet)
    return EncodedAudio(buffer.getvalue(), mime, codec, samples.size / SAMPLE_RATE)


def decode(data: bytes) -> np.ndarray:
    """Decode any supported file back to 16 kHz mono float32 (used by tests and diagnostics)."""
    out: list[np.ndarray] = []
    with av.open(io.BytesIO(data)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                out.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            out.append(resampled.to_ndarray().reshape(-1))
    return np.concatenate(out) if out else np.empty(0, dtype=np.float32)
