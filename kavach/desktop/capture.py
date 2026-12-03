"""Capture what the laptop is playing (the caller's voice) via WASAPI loopback.

Loopback records the speaker output, so on a WhatsApp or Phone Link call it hears
the other person, not the user's microphone. Audio is resampled to 16 kHz mono and
kept in a rolling buffer that the analysis loop reads from.
"""
from __future__ import annotations

import ctypes
import threading
import warnings
from collections import deque
from contextlib import contextmanager

import numpy as np
from scipy.signal import resample_poly

# pycaw (via comtypes) must initialise COM before soundcard does, or soundcard
# treats the already-initialised state as an error.
import kavach.desktop.calls  # noqa: F401
import soundcard as sc  # noqa: E402

# a short gap in the loopback stream is harmless for 4 s windows; don't flood the console
warnings.filterwarnings("ignore", message="data discontinuity in recording")

SR = 16_000
DEVICE_SR = 48_000
BLOCK_S = 0.5
COINIT_MULTITHREADED = 0x0


@contextmanager
def com_thread():
    """COM must be initialised in every thread that talks to audio devices."""
    hr = ctypes.windll.ole32.CoInitializeEx(None, COINIT_MULTITHREADED)
    try:
        yield
    finally:
        if hr in (0, 1):  # S_OK / S_FALSE: this call owns an initialisation to undo
            ctypes.windll.ole32.CoUninitialize()


class LoopbackCapture:
    """Records the speaker output. With no speaker_name it follows the Windows default
    output, so plugging in headphones mid-call moves the capture to the headphones."""

    def __init__(self, speaker_name: str | None = None, buffer_s: float = 120.0):
        self.speaker_name = speaker_name
        self.device_name = self._speaker().name
        self.device_changes = 0
        self.last_error: str | None = None
        self.blocks: deque[np.ndarray] = deque(maxlen=int(buffer_s / BLOCK_S))
        self.total_samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _speaker(self):
        return sc.get_speaker(self.speaker_name) if self.speaker_name else sc.default_speaker()

    def _run(self) -> None:
        frames = int(DEVICE_SR * BLOCK_S)
        with com_thread():
            while not self._stop.is_set():
                try:
                    speaker = self._speaker()
                    if speaker.name != self.device_name:
                        self.device_name = speaker.name
                        self.device_changes += 1
                    device = sc.get_microphone(id=speaker.id, include_loopback=True)
                    with device.recorder(samplerate=DEVICE_SR, channels=1) as rec:
                        while not self._stop.is_set():
                            data = rec.record(numframes=frames)
                            mono = data.mean(axis=1) if data.ndim > 1 else data
                            block = resample_poly(mono, SR, DEVICE_SR).astype(np.float32)
                            with self._lock:
                                self.blocks.append(block)
                                self.total_samples += len(block)
                            if not self.speaker_name and self._speaker().id != speaker.id:
                                break  # default output changed: reopen on the new device
                except Exception as e:  # device unplugged or invalidated mid-recording
                    self.last_error = f"{type(e).__name__}: {e}"
                    self._stop.wait(1.0)

    def start(self) -> "LoopbackCapture":
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def last(self, seconds: float) -> np.ndarray:
        """The most recent `seconds` of audio (shorter at the start of a call)."""
        with self._lock:
            audio = np.concatenate(list(self.blocks)) if self.blocks else np.zeros(0, np.float32)
        return audio[-int(seconds * SR):]

    def since(self, sample_index: int) -> tuple[np.ndarray, int]:
        """Audio captured after `sample_index` (absolute count), and the new index."""
        with self._lock:
            audio = np.concatenate(list(self.blocks)) if self.blocks else np.zeros(0, np.float32)
            total = self.total_samples
        start_in_buffer = len(audio) - (total - sample_index)
        return audio[max(0, start_in_buffer):], total


def is_speech(x: np.ndarray, threshold_db: float = -45.0) -> bool:
    """Crude energy check so silence and hold music gaps are skipped."""
    if len(x) == 0:
        return False
    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12
    return 20 * np.log10(rms) > threshold_db
