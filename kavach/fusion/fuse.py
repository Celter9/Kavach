"""Combine the three signals into one 0-100 risk score with reasons and advice.

There is no dataset of real calls labelled on all three signals, so fusion is a
transparent rule ("noisy-OR"): each signal is an independent piece of evidence,
and the risk is the chance that at least one of them is right. Each weight caps
how far a single signal can push the score on its own.

The voice detector is trained on ASVspoof studio speech and scores some real-world voices
(e.g. a Hindi podcast) as fake, so the voice counts only when it is clearly synthetic
(VOICE_MIN) and on its own it can raise at most a "Suspicious" warning, never "High risk".
"""
from __future__ import annotations

from dataclasses import dataclass, field

WEIGHTS = {"voice": 0.65, "text": 0.9, "network": 0.8}
VOICE_MIN = 0.7  # default; each voice model sets its own (see engine.VOICE_THRESHOLDS)
LEVELS = [(70, "red", "High risk"), (40, "amber", "Suspicious"), (0, "green", "No warning signs")]

TACTIC_LABELS = {
    "urgency": "pressure to act right now",
    "authority": "claims to be police, bank or an official",
    "secrecy": "asks you to keep it secret",
    "fear": "threatens arrest, blocking or legal action",
    "payment": "asks for money or a transfer",
    "credentials": "asks for OTP, PIN, card details or an app install",
    "reward": "promises easy money or a prize",
}
ADVICE = {
    "voice": "Ask something only the real person would know, or hang up and call them back on their saved number.",
    "payment": "Do not send money during this call. Verify first through a number you already trust.",
    "credentials": "Never share an OTP, PIN or card details. No bank or official will ask for them on a call.",
    "authority": "Police, CBI and banks never demand money or 'digital arrest' over a call. Hang up and call the official number.",
    "secrecy": "Being told to keep it secret is a classic scam sign. Tell a family member before doing anything.",
    "network": "This number or UPI ID has been linked to reported scams.",
}


@dataclass
class Assessment:
    risk: int
    level: str
    label: str
    signals: dict
    reasons: list[str] = field(default_factory=list)
    advice: list[str] = field(default_factory=list)


def fuse(voice: float | None = None, text: float | None = None, network: float | None = None,
         tactics: dict[str, float] | None = None, network_reason: str | None = None,
         voice_min: float | None = None) -> Assessment:
    """Each signal is a 0-1 probability; None means not available yet."""
    voice_min = VOICE_MIN if voice_min is None else voice_min
    signals = {"voice": voice, "text": text, "network": network}
    evidence = dict(signals)
    if voice is not None:
        # models differ in where "fake" starts (0.25 to 0.7), so the voice's evidence is rescaled:
        # below the model's threshold none; at it 0.65 (just "Suspicious"); rising to 1.0
        evidence["voice"] = (0.65 + 0.35 * (voice - voice_min) / (1 - voice_min)) if voice >= voice_min else None
    not_scam = 1.0
    for name, p in evidence.items():
        if p is not None:
            not_scam *= 1 - WEIGHTS[name] * p
    risk = round(100 * (1 - not_scam))
    level, label = next((lvl, lab) for threshold, lvl, lab in LEVELS if risk >= threshold)

    reasons, advice = [], []
    if voice is not None and voice >= voice_min:
        reasons.append("Voice sounds AI-generated")
        advice.append(ADVICE["voice"])
    tactics = tactics or {}
    if text is not None and text >= 0.5 and tactics:
        reasons.append("Scam tactics: " + "; ".join(TACTIC_LABELS[t] for t in tactics))
        for t in ("payment", "credentials", "authority", "secrecy"):
            if t in tactics:
                advice.append(ADVICE[t])
    if network is not None and network >= 0.5:
        reasons.append(network_reason or "Linked to a reported scam ring")
        advice.append(ADVICE["network"])
    return Assessment(risk, level, label, signals, reasons, list(dict.fromkeys(advice)))
