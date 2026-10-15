"""Speech-to-text with OpenAI Whisper (runs locally, handles Hindi, English and code-mixed speech)."""
from __future__ import annotations

import numpy as np
import torch


class Transcriber:
    def __init__(self, size: str = "small", device: str | None = None):
        import whisper

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = whisper.load_model(size, device=self.device)

    def transcribe(self, audio16k: np.ndarray, language: str | None = None) -> dict:
        """audio16k: mono float32 at 16 kHz. Returns {'text', 'language'}."""
        if len(audio16k) < 16000 * 0.5:
            return {"text": "", "language": language}
        out = self.model.transcribe(
            audio16k.astype(np.float32),
            language=language,
            fp16=self.device == "cuda",
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
        )
        return {"text": out["text"].strip(), "language": out.get("language")}
