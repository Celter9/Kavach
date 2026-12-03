"""Pretrained XLS-R + AASIST fake-voice detector by Eliya Segev (CC-BY-NC-4.0).

huggingface.co/eliya/forensics_0.3B_xlsr_wild_deepfake_classifier, trained on 5M+ real and
fake clips with codec/noise/room augmentation. Our ASVspoof-only CNN flagged real Indian
voices (a Hindi podcast, a friend on WhatsApp) as fake; this model does not.

Only model.py, config.json and checkpoint_epoch_4.safetensors from the repo are needed, in
models/eliya_xlsr_wild/. The backbone is built from its config so its own pretrained weights
(another 1.27 GB) are never downloaded, then overwritten by the checkpoint.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "eliya_xlsr_wild"
WEIGHTS = MODEL_DIR / "checkpoint_epoch_4.safetensors"


def available() -> bool:
    return WEIGHTS.exists() and (MODEL_DIR / "model.py").exists()


class EliyaDetector:
    name = "eliya_xlsr_wild"

    def __init__(self, device: torch.device):
        from safetensors.torch import load_file
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        spec = importlib.util.spec_from_file_location("eliya_model", MODEL_DIR / "model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original = Wav2Vec2Model.from_pretrained
        Wav2Vec2Model.from_pretrained = classmethod(lambda cls, name, **kw: cls(Wav2Vec2Config.from_pretrained(name)))
        try:
            model = module.DeepfakeDetector()
        finally:
            Wav2Vec2Model.from_pretrained = original
        missing, _ = model.load_state_dict(load_file(WEIGHTS), strict=False)  # 4 unused projection.* keys
        if missing:
            raise RuntimeError(f"eliya checkpoint is missing {len(missing)} weights, e.g. {missing[:3]}")
        self.device = device
        self.model = model.to(device).eval()

    @torch.no_grad()
    def score(self, window: np.ndarray) -> float:
        """Probability that the window is fake. The model is trained with 1 = real."""
        x = torch.from_numpy(window.astype(np.float32))
        x = x / (x.abs().max() + 1e-8)  # the model's own inference.py peak-normalises
        with torch.autocast("cuda", enabled=self.device.type == "cuda"):
            logit = self.model(x.unsqueeze(0).to(self.device))
        return 1.0 - float(torch.sigmoid(logit.float())[0])
