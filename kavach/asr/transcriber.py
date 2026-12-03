"""Speech-to-text with OpenAI Whisper (runs locally, handles Hindi, English and code-mixed speech)."""
from __future__ import annotations

import threading

import numpy as np
import torch


class Transcriber:
    def __init__(self, size: str = "small", device: str | None = None):
        import whisper

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = whisper.load_model(size, device=self.device)
        self._lock = threading.Lock()  # the app may transcribe a live call and a voice note at once

    def transcribe(self, audio16k: np.ndarray, language: str | None = None, task: str = "translate") -> dict:
        """audio16k: mono float32 at 16 kHz. Returns {'text', 'language'}.

        Default task is "translate" (to English): Whisper small misspells Hindi words in
        Devanagari ("डिजिटल अरेस्ट" -> "दिजिटल आरेच्ट"), which hides them from the tactic
        tagger, while its English translation keeps the meaning. On a real WhatsApp call
        reading a digital-arrest script, scam score went from 0.02 to 1.00.
        """
        if len(audio16k) < 16000 * 0.5:
            return {"text": "", "language": language}
        with self._lock:
            return self._transcribe(audio16k, language, task)

    def _transcribe(self, audio16k: np.ndarray, language: str | None, task: str) -> dict:
        out = self.model.transcribe(
            audio16k.astype(np.float32),
            language=language,
            task=task,
            fp16=self.device == "cuda",
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
        )
        return {"text": out["text"].strip(), "language": out.get("language")}
