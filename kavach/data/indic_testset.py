"""Evaluate the voice detector on the team's own Indian-accent test set (Kavach-Indic).

Folder layout (wav, flac, ogg or mp3; any sample rate):
  data/kavach_indic/real/<speaker>_<n>.wav    genuine recordings, made with consent
  data/kavach_indic/fake/<speaker>_<n>.wav    the same speakers cloned with an open tool (e.g. XTTS-v2)

Each clip is scored as-is and through each simulated phone condition.

  python -m kavach.data.indic_testset [--model student_kd]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from kavach.engine import VoiceDetector, load_audio
from kavach.voice.metrics import eer
from kavach.voice.telephony import PRESETS, degrade

ROOT = Path(__file__).resolve().parents[2]
TESTSET = ROOT / "data" / "kavach_indic"
EXTS = {".wav", ".flac", ".ogg", ".mp3"}


def clips() -> list[tuple[Path, int]]:
    out = []
    for label, sub in ((0, "real"), (1, "fake")):
        out += [(p, label) for p in sorted((TESTSET / sub).glob("*")) if p.suffix.lower() in EXTS]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    items = clips()
    n_fake = sum(lbl for _, lbl in items)
    if n_fake == 0 or n_fake == len(items):
        print(f"Need both real and fake clips in {TESTSET}/real and {TESTSET}/fake (found {len(items)}).")
        return
    detector = VoiceDetector(args.model)
    print(f"Kavach-Indic: {len(items) - n_fake} real, {n_fake} fake clips; model {detector.name}")
    labels = np.array([lbl for _, lbl in items])
    audio = [load_audio(p) for p, _ in items]
    for preset in PRESETS:
        scores = []
        for i, x in enumerate(audio):
            x = degrade(x, preset, seed=i)
            win = 4 * 16000
            windows = [x[s:s + win] for s in range(0, max(1, len(x) - win + 1), 2 * 16000)]
            scores.append(np.mean([detector.score(w) for w in windows]))
        print(f"  {preset:<11} EER {100 * eer(labels, np.array(scores))[0]:5.1f}%")


if __name__ == "__main__":
    main()
