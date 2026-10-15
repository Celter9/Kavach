import numpy as np

from kavach.voice.metrics import eer


def test_perfect_separation_is_zero():
    assert eer([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])[0] == 0.0


def test_reversed_scores_is_one():
    assert eer([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])[0] == 1.0


def test_random_scores_near_half():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 20000)
    assert abs(eer(labels, rng.random(20000))[0] - 0.5) < 0.02
