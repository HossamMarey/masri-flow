"""Microphone capture plus the pre-upload pipeline (silence trimming, compression)."""

from masri_flow.audio.capture import CHANNELS, SAMPLE_RATE, AudioRecorder, ChunkingConfig

__all__ = ["CHANNELS", "SAMPLE_RATE", "AudioRecorder", "ChunkingConfig"]
