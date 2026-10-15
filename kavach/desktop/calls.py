"""Detect when a WhatsApp Desktop or Phone Link call is playing audio on this PC.

Windows lists every app that has an audio session. A call app with an *active*
session (currently producing sound) is treated as an ongoing call.
"""
from __future__ import annotations

from pycaw.pycaw import AudioUtilities

CALL_APPS = {
    "whatsapp.exe": "WhatsApp",
    "whatsapp.root.exe": "WhatsApp",
    "phoneexperiencehost.exe": "Phone Link",
    "yourphone.exe": "Phone Link",
}
ACTIVE = 1  # AudioSessionStateActive


def active_call_app(extra_apps: dict[str, str] | None = None) -> str | None:
    """Name of a call app currently playing audio, or None."""
    apps = {**CALL_APPS, **(extra_apps or {})}
    for session in AudioUtilities.GetAllSessions():
        proc = session.Process
        if proc is None:
            continue
        name = proc.name().lower()
        if name in apps and session.State == ACTIVE:
            return apps[name]
    return None


def audio_apps() -> list[str]:
    """All apps with an audio session (for settings and debugging)."""
    return sorted({s.Process.name() for s in AudioUtilities.GetAllSessions() if s.Process})
