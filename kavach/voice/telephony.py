"""Phone-channel simulation: make clean audio sound like it went through a call.

Deepfake detectors trained on clean studio audio often fail on real calls, where
speech is band-limited, resampled to 8 kHz, companded by the codec and loses
packets. This module recreates those effects with NumPy/SciPy so the detector is
trained and evaluated under call conditions.

Input and output: mono float32 waveforms at 16 kHz (what speech models expect).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfiltfilt

SR = 16_000
PHONE_SR = 8_000

# fixed conditions for evaluation; training uses random_phone_augment()
PRESETS = {
    "clean": {},
    "landline": {"band": (300, 3400), "mulaw": True},
    "mobile": {"band": (300, 3400), "mulaw": True, "snr_db": 20, "loss": 0.02},
    "noisy_voip": {"band": (200, 3600), "mulaw": True, "snr_db": 10, "loss": 0.08},
    # wideband audio with automatic gain control, like a WhatsApp call heard through the laptop
    "agc": {"agc_db": 24},
    # a caller in an echoey room, heard through a laptop that levels the volume
    # (matches what was measured on a real Windows loopback capture)
    "laptop_call": {"rt60": 0.4, "agc_db": 24},
}


def reverb(x: np.ndarray, rt60: float, rng: np.random.Generator, wet: float = 1.0) -> np.ndarray:
    """Room echo from a synthetic impulse response (exponentially decaying noise)."""
    n = max(1, int(rt60 * SR))
    t = np.arange(n) / SR
    h = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    h[0] = 1.0 / max(wet, 1e-3)  # direct path; lower wet = drier room
    y = fftconvolve(x, h)[: len(x)]
    return y / (np.max(np.abs(y)) + 1e-9) * (np.max(np.abs(x)) + 1e-9)


def agc(x: np.ndarray, max_gain_db: float = 24.0, target_db: float = -20.0, frame_ms: int = 20) -> np.ndarray:
    """Automatic gain control: lift quiet frames towards a target level, leave loud ones alone.

    Call apps and laptop audio drivers do this, and it changes exactly the quiet
    parts between words that a detector can otherwise lean on.
    """
    n = int(SR * frame_ms / 1000)
    frames = max(1, len(x) // n)
    rms = np.array([np.sqrt(np.mean(x[i * n:(i + 1) * n] ** 2)) + 1e-6 for i in range(frames)])
    gain_db = np.clip(target_db - 20 * np.log10(rms), 0.0, max_gain_db)
    smoothed = np.empty_like(gain_db)  # gain rises more slowly than it falls, like a real AGC
    g = gain_db[0]
    for i, target in enumerate(gain_db):
        g += (target - g) * (0.5 if target > g else 0.8)
        smoothed[i] = g
    gain = np.interp(np.arange(len(x)), np.arange(frames) * n + n / 2, 10 ** (smoothed / 20))
    return np.clip(x * gain, -1.0, 1.0)


def noise_gate(x: np.ndarray, threshold_db: float = -45.0, frame_ms: int = 20) -> np.ndarray:
    """Noise suppression: mute frames below a threshold, as many call apps do between words."""
    n = int(SR * frame_ms / 1000)
    out = x.copy()
    for i in range(0, len(x), n):
        if 20 * np.log10(np.sqrt(np.mean(x[i:i + n] ** 2)) + 1e-9) < threshold_db:
            out[i:i + n] *= 0.02
    return out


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
    agc_db: float | None = None,
    gate_db: float | None = None,
    rt60: float | None = None,
    wet: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Pass a 16 kHz waveform through a simulated call path and back to 16 kHz.

    rt60/wet model the caller's room; band/mulaw/snr/loss the phone line;
    agc_db / gate_db the call app's gain control or noise suppression at the listening end.
    """
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, dtype=np.float64)
    if rt60:
        x = reverb(x, rt60, rng, wet)
    if band is None and not mulaw and snr_db is None and loss == 0:
        y = x
        if agc_db is not None:
            y = agc(y, agc_db)
        if gate_db is not None:
            y = noise_gate(y, gate_db)
        return y.astype(np.float32)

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
    y = y * peak / 0.9
    if agc_db is not None:
        y = agc(y, agc_db)
    if gate_db is not None:
        y = noise_gate(y, gate_db)
    return y.astype(np.float32)


def degrade(x: np.ndarray, preset: str, seed: int = 0) -> np.ndarray:
    return phone_channel(x, rng=np.random.default_rng(seed), **PRESETS[preset])


def random_phone_augment(x: np.ndarray, rng: np.random.Generator, p_clean: float = 0.3) -> np.ndarray:
    """Training augmentation: a random call path.

    Room: echo (40%) or dry.
    Line: wideband (as on WhatsApp, probability p_clean) or a narrowband phone line.
    App processing, independently: gain control (40%), noise suppression (20%), or none.
    """
    app = rng.random()
    processing = {
        "agc_db": rng.uniform(12, 30) if app < 0.4 else None,
        "gate_db": rng.uniform(-55, -40) if 0.4 <= app < 0.6 else None,
    }
    if rng.random() < 0.4:
        processing.update(rt60=rng.uniform(0.15, 0.8), wet=rng.uniform(0.3, 1.0))
    if rng.random() < p_clean:
        return phone_channel(x, rng=rng, **processing)
    return phone_channel(
        x,
        band=(rng.uniform(150, 400), rng.uniform(3200, 3800)),
        mulaw=rng.random() < 0.8,
        snr_db=rng.uniform(5, 30) if rng.random() < 0.7 else None,
        loss=rng.uniform(0, 0.1) if rng.random() < 0.5 else 0.0,
        rng=rng,
        **processing,
    )
