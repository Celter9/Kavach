"""Live call protection loop, shared by the command line (`python -m kavach guard`) and the app.

Guard.run() waits for a WhatsApp / Phone Link call (or starts at once), listens to the
caller, updates the risk every 2 s and saves a report when the call ends. It reports what
is happening through on_event(dict) so each front end can show it its own way.

Events: waiting | call_started | update | device_changed | caller_found | call_ended | stopped
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Callable

import numpy as np
import soundfile as sf

from kavach.desktop.calls import active_call_app
from kavach.desktop.caller_id import detect_caller
from kavach.desktop.capture import SR, LoopbackCapture, com_thread, is_speech
from kavach.engine import KavachEngine, save_report

CALL_END_GRACE_S = 5.0  # a call app silent this long means the call has ended


class Guard:
    def __init__(self, engine: KavachEngine, on_event: Callable[[dict], None], auto: bool = True,
                 caller: str | None = None, text_every: float = 6.0, save_audio: bool = False):
        self.engine, self.on_event = engine, on_event
        self.auto, self.caller, self.text_every, self.save_audio = auto, caller, text_every, save_audio
        self.stop_event = threading.Event()
        self.paused = threading.Event()  # set = not listening for new calls
        self.finished = False  # plain flag: polled by the CLI, whose Ctrl+C can corrupt Thread.join

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        with com_thread():  # runs on a worker thread; Windows audio APIs need COM there
            self._run()

    def _run(self) -> None:
        try:
            while not self.stop_event.is_set():
                app = None
                if self.auto:
                    self.on_event({"type": "waiting"})
                    while not self.stop_event.is_set():
                        if not self.paused.is_set() and (app := active_call_app()) is not None:
                            break
                        self.stop_event.wait(1.0)
                    if self.stop_event.is_set():
                        break
                self._guard_call(app)
                if not self.auto:
                    break
        finally:
            self.finished = True
            self.on_event({"type": "stopped"})

    def _guard_call(self, app: str | None) -> None:
        engine = self.engine
        cap = LoopbackCapture().start()
        session = engine.new_session(caller=self.caller or detect_caller(), app=app or "manual")
        self.on_event({"type": "call_started", "app": session.app, "caller": session.caller,
                       "device": cap.device_name})
        text_index, last_text, quiet_since = 0, time.time(), None
        # speech-to-text runs in the background so the voice check keeps its 2 s rhythm
        asr_pool, asr_job = ThreadPoolExecutor(max_workers=1), None
        audio_index, recorded = 0, []
        device = cap.device_name
        try:
            while not self.stop_event.wait(2.0):
                if cap.device_name != device:
                    device = cap.device_name
                    self.on_event({"type": "device_changed", "device": device})
                if session.caller is None and (found := detect_caller()):
                    session.caller = found
                    self.on_event({"type": "caller_found", "caller": found})
                if self.save_audio:
                    chunk, audio_index = cap.since(audio_index)
                    recorded.append(chunk)
                window = cap.last(4.0)
                if len(window) >= SR and is_speech(window):
                    session.add_audio(window)
                if asr_job is not None and asr_job.done():
                    session.add_transcript(asr_job.result()["text"])
                    asr_job = None
                if engine.asr and asr_job is None and time.time() - last_text >= self.text_every:
                    chunk, text_index = cap.since(text_index)
                    if is_speech(chunk):
                        asr_job = asr_pool.submit(engine.asr.transcribe, chunk)
                    last_text = time.time()
                assessment, text_info = session.assess()
                self.on_event({"type": "update", "assessment": asdict(assessment),
                               "transcript": " ".join(session.transcript),
                               "highlights": text_info.get("highlights", []),
                               "elapsed_s": round(time.time() - session.started)})
                if self.auto:
                    quiet_since = None if active_call_app() else (quiet_since or time.time())
                    if quiet_since and time.time() - quiet_since > CALL_END_GRACE_S:
                        break
        finally:
            cap.stop()
            # never block on a half-finished transcript: saving the report matters more
            if asr_job is not None and asr_job.done():
                session.add_transcript(asr_job.result()["text"])
            asr_pool.shutdown(wait=False, cancel_futures=True)
            rep = session.report()
            html = save_report(rep)
            audio_path = None
            if self.save_audio and recorded:
                audio_path = html.with_suffix(".wav")
                sf.write(audio_path, np.concatenate(recorded), SR)
            self.on_event({"type": "call_ended", "report": rep, "report_path": str(html),
                           "audio_path": str(audio_path) if audio_path else None})
