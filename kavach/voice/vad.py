"""Speech detection with Silero VAD, so the voice check only scores windows that are speech.

On a real WhatsApp call only ~17% of the caller audio was speech; the rest (silence,
breathing, line noise) passed the old loudness check and was often scored as "fake".
"""
from __future__ import annotations

import numpy as np
import torch

SR = 16_000
MIN_SPEECH = 0.5  # a window is scored only if at least half of it is speech

_model = None


def speech_fraction(window: np.ndarray) -> float:
    """Share of the window (16 kHz mono) that Silero VAD marks as speech."""
    global _model
    from silero_vad import get_speech_timestamps, load_silero_vad

    if _model is None:
        _model = load_silero_vad()
    if len(window) == 0:
        return 0.0
    stamps = get_speech_timestamps(torch.from_numpy(window.astype(np.float32)), _model, sampling_rate=SR)
    return sum(t["end"] - t["start"] for t in stamps) / len(window)


def is_voice(window: np.ndarray) -> bool:
    return speech_fraction(window) >= MIN_SPEECH
