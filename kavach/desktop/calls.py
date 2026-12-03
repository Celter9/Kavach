"""Detect when a WhatsApp Desktop or Phone Link call is playing audio on this PC.

Windows lists every app that has an audio session. A call app with an *active*
session (currently producing sound) is treated as an ongoing call.
"""
from __future__ import annotations

import psutil
from pycaw.pycaw import AudioUtilities

CALL_APPS = {
    "whatsapp.exe": "WhatsApp",
    "whatsapp.root.exe": "WhatsApp",
    "phoneexperiencehost.exe": "Phone Link",
    "yourphone.exe": "Phone Link",
}
ACTIVE = 1  # AudioSessionStateActive


def _sessions() -> list[tuple[str, int]]:
    """(process name, state) for every audio session. Apps can close while we look;
    those are skipped."""
    out = []
    for session in AudioUtilities.GetAllSessions():
        try:
            if session.Process is not None:
                out.append((session.Process.name(), session.State))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def active_call_app(extra_apps: dict[str, str] | None = None) -> str | None:
    """Name of a call app currently playing audio, or None."""
    apps = {**CALL_APPS, **(extra_apps or {})}
    for name, state in _sessions():
        if name.lower() in apps and state == ACTIVE:
            return apps[name.lower()]
    return None


def audio_apps() -> list[str]:
    """All apps with an audio session (for settings and debugging)."""
    return sorted({name for name, _ in _sessions()})
