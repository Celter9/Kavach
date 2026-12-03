import av
import numpy as np

from kavach.engine import SR, load_audio


def test_m4a_voice_notes_load(tmp_path):
    t = np.arange(SR * 3) / SR
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    path = tmp_path / "note.m4a"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("aac", rate=SR)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray((tone * 32767).astype(np.int16).reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = SR
        for packet in list(stream.encode(frame)) + list(stream.encode(None)):
            out.mux(packet)
    audio = load_audio(path)
    assert abs(len(audio) / SR - 3) < 0.2
    assert 0.15 < np.sqrt(np.mean(audio[SR // 2:-SR // 2] ** 2)) < 0.25  # the tone survives decoding
