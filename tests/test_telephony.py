import numpy as np
from scipy.signal import welch

from kavach.voice.telephony import PRESETS, SR, degrade, random_phone_augment


def _tones(seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (0.3 * np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 6000 * t)).astype(np.float32)


def _power_at(x: np.ndarray, hz: float) -> float:
    f, p = welch(x, fs=SR, nperseg=2048)
    return p[np.argmin(np.abs(f - hz))]


def test_presets_keep_length_and_dtype():
    x = _tones()
    for name in PRESETS:
        y = degrade(x, name)
        assert y.shape == x.shape and y.dtype == np.float32


def test_clean_is_unchanged():
    x = _tones()
    assert np.allclose(degrade(x, "clean"), x)


def test_landline_cuts_high_frequencies_keeps_voice_band():
    x = _tones()
    y = degrade(x, "landline")
    assert _power_at(y, 6000) < _power_at(x, 6000) * 1e-3
    assert _power_at(y, 1000) > _power_at(x, 1000) * 0.3


def test_agc_lifts_quiet_parts_more_than_loud():
    from kavach.voice.telephony import agc

    t = np.arange(SR) / SR
    x = np.concatenate([0.003 * np.sin(2 * np.pi * 300 * t), 0.3 * np.sin(2 * np.pi * 300 * t)])
    y = agc(x, 24)
    quiet_gain = np.std(y[2000:14000]) / np.std(x[2000:14000])
    loud_gain = np.std(y[18000:30000]) / np.std(x[18000:30000])
    assert quiet_gain > 8 and loud_gain < 1.5


def test_reverb_fills_pauses_with_echo():
    from kavach.voice.telephony import reverb

    x = np.zeros(SR, dtype=np.float64)
    x[:1600] = np.random.default_rng(0).standard_normal(1600) * 0.3
    y = reverb(x, 0.5, np.random.default_rng(1))
    assert np.std(y[3200:6400]) > 100 * (np.std(x[3200:6400]) + 1e-9)


def test_augment_is_reproducible():
    x = _tones()
    assert np.array_equal(random_phone_augment(x, np.random.default_rng(5)),
                          random_phone_augment(x, np.random.default_rng(5)))
