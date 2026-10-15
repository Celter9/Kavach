"""Equal error rate (EER), the standard spoof-detection metric.

Scores are "probability the audio is fake". EER is the error rate at the threshold
where real speech wrongly flagged as fake equals fake speech wrongly passed as real.
Lower is better; 50% is chance.
"""
from __future__ import annotations

import numpy as np


def eer(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Return (EER, threshold). labels: 1 = fake, 0 = real."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores)
    s, y = scores[order], labels[order]
    n_fake, n_real = y.sum(), len(y) - y.sum()
    # threshold just above s[i]: everything up to i is called real
    fake_passed = np.concatenate([[0], np.cumsum(y)]) / n_fake          # false acceptance of fakes
    real_flagged = 1 - np.concatenate([[0], np.cumsum(1 - y)]) / n_real  # false alarms on real speech
    i = int(np.argmin(np.abs(fake_passed - real_flagged)))
    thresholds = np.concatenate([[s[0] - 1e-6], s])
    return float((fake_passed[i] + real_flagged[i]) / 2), float(thresholds[i])
