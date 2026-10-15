"""Phone-channel simulation: make clean audio sound like it went through a call.

Deepfake detectors trained on clean studio audio often fail on real calls, where
speech is band-limited, resampled to 8 kHz, companded by the codec and loses
packets. This module recreates those effects with NumPy/SciPy so the detector is
trained and evaluated under call conditions.

Input and output: mono float32 waveforms at 16 kHz (what speech models expect).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 16_000
PHONE_SR = 8_000

# fixed conditions for evaluation; training uses random_phone_augment()
PRESETS = {
    "clean": {},
    "landline": {"band": (300, 3400), "mulaw": True},
    "mobile": {"band": (300, 3400), "mulaw": True, "snr_db": 20, "loss": 0.02},
    "noisy_voip": {"band": (200, 3600), "mulaw": True, "snr_db": 10, "loss": 0.08},
}


def bandpass(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    sos = butter(6, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x)


def mulaw_roundtrip(x: np.ndarray, mu: int = 255) -> np.ndarray:
    """G.711 mu-law: compress, quantise to 8 bits, expand."""
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    y = np.round((y + 1) / 2 * mu) / mu * 2 - 1
    return np.sign(y) * ((1 + mu) ** np.abs(y) - 1) / mu


def packet_loss(x: np.ndarray, sr: int, p: float, rng: np.random.Generator, frame_ms: int = 20) -> np.ndarray:
    """Drop 20 ms frames with probability p; conceal each by repeating the previous frame."""
    n = int(sr * frame_ms / 1000)
    out = x.copy()
    for start in range(n, len(x) - n + 1, n):
        if rng.random() < p:
            out[start:start + n] = out[start - n:start]
    return out


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    signal_power = np.mean(x**2) + 1e-12
    noise = rng.standard_normal(len(x))
    noise *= np.sqrt(signal_power / 10 ** (snr_db / 10) / np.mean(noise**2))
    return x + noise


def phone_channel(
    x: np.ndarray,
    band: tuple[float, float] | None = None,
    mulaw: bool = False,
    snr_db: float | None = None,
    loss: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Pass a 16 kHz waveform through a simulated phone line and back to 16 kHz."""
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, dtype=np.float64)
    if band is None and not mulaw and snr_db is None and loss == 0:
        return x.astype(np.float32)

    y = bandpass(x, SR, *band) if band else x
    y = resample_poly(y, PHONE_SR, SR)
    peak = np.max(np.abs(y)) + 1e-9
    y = y / peak * 0.9
    if mulaw:
        y = mulaw_roundtrip(y)
    if loss > 0:
        y = packet_loss(y, PHONE_SR, loss, rng)
    if snr_db is not None:
        y = add_noise(y, snr_db, rng)
    y = resample_poly(y, SR, PHONE_SR)[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return (y * peak / 0.9).astype(np.float32)


def degrade(x: np.ndarray, preset: str, seed: int = 0) -> np.ndarray:
    return phone_channel(x, rng=np.random.default_rng(seed), **PRESETS[preset])


def random_phone_augment(x: np.ndarray, rng: np.random.Generator, p_clean: float = 0.3) -> np.ndarray:
    """Training augmentation: a random call condition, or untouched audio with probability p_clean."""
    if rng.random() < p_clean:
        return np.asarray(x, dtype=np.float32)
    return phone_channel(
        x,
        band=(rng.uniform(150, 400), rng.uniform(3200, 3800)),
        mulaw=rng.random() < 0.8,
        snr_db=rng.uniform(5, 30) if rng.random() < 0.7 else None,
        loss=rng.uniform(0, 0.1) if rng.random() < 0.5 else 0.0,
        rng=rng,
    )
