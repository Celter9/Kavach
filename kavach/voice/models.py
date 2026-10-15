"""Fake-voice detectors. All take a batch of 16 kHz waveforms and return one logit per clip
(positive = fake).

  SpecCNN      log-mel spectrogram + small residual CNN. width=32 is the baseline,
               width=12 is the tiny on-device student (~0.1M parameters).
  W2VDetector  pretrained wav2vec2 / WavLM encoder with a learned mix of its layers;
               the large "teacher" model.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio


class LogMel(nn.Module):
    def __init__(self, n_mels: int = 80):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=512, hop_length=160, n_mels=n_mels)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=wave.device.type, enabled=False):
            spec = torch.log(self.mel(wave.float()) + 1e-6)
        mean = spec.mean(dim=(-1), keepdim=True)
        std = spec.std(dim=(-1), keepdim=True) + 1e-5
        return ((spec - mean) / std).unsqueeze(1)  # (B, 1, mels, frames)


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out),
        )
        self.skip = (nn.Identity() if stride == 1 and c_in == c_out
                     else nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out)))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class SpecCNN(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        w = width
        self.frontend = LogMel()
        self.net = nn.Sequential(
            nn.Conv2d(1, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
            ResBlock(w, w, 1), ResBlock(w, 2 * w, 2), ResBlock(2 * w, 4 * w, 2), ResBlock(4 * w, 4 * w, 2),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(8 * w, 1))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        h = self.net(self.frontend(wave))          # (B, C, F, T)
        h = h.mean(dim=2)                           # pool frequency
        pooled = torch.cat([h.mean(-1), h.amax(-1)], dim=1)
        return self.head(pooled).squeeze(-1)


class W2VDetector(nn.Module):
    def __init__(self, name: str = "facebook/wav2vec2-base"):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(name)
        self.encoder.feature_extractor._freeze_parameters()
        n_layers = self.encoder.config.num_hidden_layers + 1
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))
        dim = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        wave = (wave - wave.mean(-1, keepdim=True)) / (wave.std(-1, keepdim=True) + 1e-5)
        hidden = self.encoder(wave, output_hidden_states=True).hidden_states
        stacked = torch.stack(hidden, dim=0)                       # (L, B, T, D)
        w = torch.softmax(self.layer_weights, 0).view(-1, 1, 1, 1)
        mixed = (w * stacked).sum(0).mean(1)                       # (B, D)
        return self.head(mixed).squeeze(-1)


def build(kind: str) -> nn.Module:
    if kind == "cnn":
        return SpecCNN(width=32)
    if kind == "student":
        return SpecCNN(width=12)
    if kind == "w2v":
        return W2VDetector()
    raise ValueError(kind)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
