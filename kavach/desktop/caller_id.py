"""Best-effort caller ID: look for a phone number in the titles of Phone Link / WhatsApp windows.

Phone Link shows the caller in its call window; when the number (not just a saved
contact name) appears in a window title, Kavach can check it against the scam
network without the user typing it.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import re

from kavach.engine import PHONE_RE, normalise_phone

CALL_PROCESSES = {"phoneexperiencehost.exe", "yourphone.exe", "whatsapp.exe", "whatsapp.root.exe"}
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32


def _process_name(hwnd: int) -> str:
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wt.DWORD(len(buf))
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value.rsplit("\\", 1)[-1].lower()
        return ""
    finally:
        kernel32.CloseHandle(handle)


def call_window_titles() -> list[tuple[str, str]]:
    """(process name, window title) for visible windows of call apps."""
    found: list[tuple[str, str]] = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def visit(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                proc = _process_name(hwnd)
                if proc in CALL_PROCESSES:
                    found.append((proc, buf.value))
        return True

    user32.EnumWindows(visit, 0)
    return found


def caller_from_titles(titles: list[str]) -> str | None:
    for title in titles:
        match = PHONE_RE.search(re.sub(r"[()]", " ", title))
        if match:
            return normalise_phone(match.group())
    return None


def detect_caller() -> str | None:
    return caller_from_titles([t for _, t in call_window_titles()])
