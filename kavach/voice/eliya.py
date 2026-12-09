"""Pretrained XLS-R / WavLM + AASIST fake-voice detectors by Eliya Segev (CC-BY-NC-4.0).

huggingface.co/eliya/forensics_0.3B_xlsr_wild_deepfake_classifier and
huggingface.co/eliya/forensics_0.3B_base_deepfake_classifier, trained on 5M+ real and fake
clips with codec/noise/room augmentation. Our ASVspoof-only CNN flagged real Indian voices
(a Hindi podcast, a friend on WhatsApp) as fake; these models do not.

Each needs model.py, config.json and its .safetensors checkpoint from its repo, in
models/<variant dir>/. The backbone is built from its config so its own pretrained weights
(another 1.27 GB) are never downloaded, then overwritten by the checkpoint.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

MODELS = Path(__file__).resolve().parents[2] / "models"
# name -> (folder, checkpoint, backbone class in transformers, its config class)
VARIANTS = {
    "eliya_wavlm_base": ("eliya_wavlm_base", "checkpoint_epoch_5.safetensors", "WavLMModel", "WavLMConfig"),
    "eliya_xlsr_wild": ("eliya_xlsr_wild", "checkpoint_epoch_4.safetensors", "Wav2Vec2Model", "Wav2Vec2Config"),
}


def available(name: str) -> bool:
    folder, weights, _, _ = VARIANTS[name]
    return (MODELS / folder / weights).exists() and (MODELS / folder / "model.py").exists()


class EliyaDetector:
    def __init__(self, name: str, device: torch.device):
        import transformers
        from safetensors.torch import load_file

        folder, weights, backbone, config = VARIANTS[name]
        spec = importlib.util.spec_from_file_location(f"{name}_model", MODELS / folder / "model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model_cls, config_cls = getattr(transformers, backbone), getattr(transformers, config)
        original = model_cls.from_pretrained
        model_cls.from_pretrained = classmethod(lambda cls, repo, **kw: cls(config_cls.from_pretrained(repo)))
        try:
            model = module.DeepfakeDetector()
        finally:
            model_cls.from_pretrained = original
        missing, _ = model.load_state_dict(load_file(MODELS / folder / weights), strict=False)
        if missing:
            raise RuntimeError(f"{name} checkpoint is missing {len(missing)} weights, e.g. {missing[:3]}")
        self.name, self.device = name, device
        self.model = model.to(device).eval()

    @torch.no_grad()
    def score(self, window: np.ndarray) -> float:
        """Probability that the window is fake. The models are trained with 1 = real."""
        x = torch.from_numpy(window.astype(np.float32))
        x = x / (x.abs().max() + 1e-8)  # the models' own inference.py peak-normalises
        with torch.autocast("cuda", enabled=self.device.type == "cuda"):
            logit = self.model(x.unsqueeze(0).to(self.device))
        return 1.0 - float(torch.sigmoid(logit.float())[0])
