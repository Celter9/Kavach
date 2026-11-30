import time

import numpy as np

from kavach.desktop import capture


class FakeSpeaker:
    def __init__(self, name):
        self.name, self.id = name, f"id-{name}"


class FakeRecorder:
    def __init__(self, fail_after):
        self.calls, self.fail_after = 0, fail_after

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def record(self, numframes):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("AUDCLNT_E_DEVICE_INVALIDATED")
        time.sleep(0.01)
        return np.zeros((numframes, 1), np.float32)


class FakeSoundcard:
    """Headphones are the default until they are 'unplugged'; then speakers take over."""

    def __init__(self):
        self.default = FakeSpeaker("Headphones")
        self.opened = []

    def default_speaker(self):
        return self.default

    def get_microphone(self, id, include_loopback):
        self.opened.append(id)
        fake = self

        class Mic:
            def recorder(self, samplerate, channels):
                if id == "id-Headphones":
                    def unplug():
                        fake.default = FakeSpeaker("Speakers")
                    rec = FakeRecorder(fail_after=3)
                    original = rec.record

                    def record(numframes):
                        if rec.calls >= 3:
                            unplug()
                        return original(numframes)
                    rec.record = record
                    return rec
                return FakeRecorder(fail_after=None)
        return Mic()


def test_capture_survives_device_unplug(monkeypatch):
    fake = FakeSoundcard()
    monkeypatch.setattr(capture, "sc", fake)
    monkeypatch.setattr(capture, "com_thread", lambda: _null())
    cap = capture.LoopbackCapture().start()
    deadline = time.time() + 5
    while time.time() < deadline and cap.device_name != "Speakers":
        time.sleep(0.05)
    samples_after_switch = cap.total_samples
    time.sleep(0.2)
    cap.stop()
    assert cap.device_name == "Speakers"
    assert cap.device_changes == 1
    assert fake.opened[:2] == ["id-Headphones", "id-Speakers"]
    assert cap.total_samples > samples_after_switch  # still recording after the switch


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
