"""ASVspoof subset loading: preload audio once, crop, and apply phone-channel conditions."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from kavach.voice.telephony import SR, degrade, random_phone_augment

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "processed" / "asvspoof_subset.csv"
CACHE_DIR = ROOT / "data" / "processed" / "audio_cache"


def load_split(split: str, manifest: Path = MANIFEST) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    """Return (waveforms as int16 arrays, labels 1=fake 0=real, attack ids) for one split, cached as .npz."""
    cache = CACHE_DIR / f"{split}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return list(z["waves"]), z["labels"], list(z["attacks"])

    with open(manifest, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    waves, labels, attacks, missing = [], [], [], 0
    for r in rows:
        path = ROOT / r["path"]
        if not path.exists():
            missing += 1
            continue
        audio, sr = sf.read(path, dtype="int16")
        assert sr == SR, f"{path} is {sr} Hz"
        waves.append(audio)
        labels.append(int(r["label"] == "spoof"))
        attacks.append(r["attack"])
    if missing:
        print(f"[dataset] {split}: {missing} files not downloaded yet; not caching", flush=True)
    else:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(cache, waves=np.array(waves, dtype=object), labels=np.array(labels), attacks=np.array(attacks))
    return waves, np.array(labels), attacks


def fit_length(x: np.ndarray, n: int, rng: np.random.Generator | None) -> np.ndarray:
    """Random crop (rng given) or take the start; repeat-pad short clips."""
    if len(x) < n:
        x = np.tile(x, int(np.ceil(n / len(x))))
    if len(x) > n:
        start = rng.integers(0, len(x) - n + 1) if rng is not None else 0
        x = x[start:start + n]
    return x


class SpoofDataset(Dataset):
    """train=True: random crops + random phone augmentation. Otherwise a fixed preset, deterministic."""

    def __init__(self, split: str, seconds: float = 4.0, train: bool = False,
                 augment: bool = True, preset: str = "clean", seed: int = 0):
        self.waves, self.labels, self.attacks = load_split(split)
        self.n = int(seconds * SR)
        self.train, self.augment, self.preset = train, augment, preset
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.waves)

    def __getitem__(self, i: int):
        x = self.waves[i].astype(np.float32) / 32768.0
        if self.train:
            x = fit_length(x, self.n, self.rng)
            if self.augment:
                x = random_phone_augment(x, self.rng)
        else:
            x = degrade(fit_length(x, self.n, None), self.preset, seed=i)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), torch.tensor(float(self.labels[i]))
