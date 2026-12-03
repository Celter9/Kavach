"""Kavach command line.

  python -m kavach analyze voice_note.ogg [--caller +919812345678]
  python -m kavach guard [--auto] [--caller +91...]     live protection for laptop calls
  python -m kavach report-scam --caller +91... [--upi name@bank]
  python -m kavach apps                                   which apps are playing audio now
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

COLORS = {"green": "\033[92m", "amber": "\033[93m", "red": "\033[91m"}
RESET = "\033[0m"


def show(assessment, compact: bool = False) -> None:
    c = COLORS[assessment.level]
    bar = "#" * (assessment.risk // 5) + "." * (20 - assessment.risk // 5)
    line = f"{c}[{bar}] {assessment.risk:3d}/100  {assessment.label}{RESET}"
    if compact:
        why = assessment.reasons[0] if assessment.reasons else ""
        print(f"\r{line}  {why[:70]:<70}", end="", flush=True)
        return
    print(line)
    for r in assessment.reasons:
        print(f"  - {r}")
    for a in assessment.advice:
        print(f"  > {a}")


def cmd_analyze(args) -> None:
    from kavach.engine import KavachEngine, save_report
    from kavach.fusion.fuse import Assessment

    engine = KavachEngine(asr_size=args.asr)
    rep = engine.analyze_file(args.file, caller=args.caller)
    print(f"\n{args.file}  ({rep['duration_s']}s)")
    if rep["transcript"]:
        print(f"Transcript: {rep['transcript']}")
    show(Assessment(**rep["assessment"]))
    print(f"Report saved: {save_report(rep)}")


def cmd_guard(args) -> None:
    from kavach.desktop.calls import active_call_app
    from kavach.desktop.capture import SR, LoopbackCapture, is_speech
    from kavach.engine import KavachEngine, save_report

    engine = KavachEngine(asr_size=args.asr)
    print("Kavach is guarding this laptop's calls. Ctrl+C to stop.")
    while True:
        app = None
        if args.auto:
            print("Waiting for a WhatsApp or Phone Link call...", flush=True)
            try:
                while (app := active_call_app()) is None:
                    time.sleep(1)
            except KeyboardInterrupt:
                print("Stopped.")
                return
            print(f"\n{app} call detected - listening to the caller.")
        from kavach.desktop.caller_id import detect_caller

        cap = LoopbackCapture().start()
        session = engine.new_session(caller=args.caller or detect_caller(), app=app or "manual")
        if session.caller:
            print(f"Caller: {session.caller}")
        text_index, last_text, quiet_since = 0, time.time(), None
        # speech-to-text runs in the background so the voice check keeps its 2 s rhythm
        asr_pool, asr_job = ThreadPoolExecutor(max_workers=1), None
        audio_index, recorded = 0, []
        device = cap.device_name
        print(f"Listening on: {device}")
        try:
            while True:
                time.sleep(2)
                if cap.device_name != device:
                    device = cap.device_name
                    print(f"\nAudio device changed - now listening on: {device}")
                if session.caller is None and (found := detect_caller()):
                    session.caller = found
                    print(f"\nCaller: {found}")
                if args.save_audio:
                    chunk, audio_index = cap.since(audio_index)
                    recorded.append(chunk)
                window = cap.last(4.0)
                if len(window) >= SR and is_speech(window):
                    session.add_audio(window)
                if asr_job is not None and asr_job.done():
                    session.add_transcript(asr_job.result()["text"])
                    asr_job = None
                if engine.asr and asr_job is None and time.time() - last_text >= args.text_every:
                    chunk, text_index = cap.since(text_index)
                    if is_speech(chunk):
                        asr_job = asr_pool.submit(engine.asr.transcribe, chunk)
                    last_text = time.time()
                assessment, _ = session.assess()
                show(assessment, compact=True)
                if args.auto:
                    quiet_since = None if active_call_app() else (quiet_since or time.time())
                    if quiet_since and time.time() - quiet_since > 5:
                        break
        except KeyboardInterrupt:
            pass
        finally:
            cap.stop()
            # never block on a half-finished transcript: saving the report matters more
            if asr_job is not None and asr_job.done():
                session.add_transcript(asr_job.result()["text"])
            asr_pool.shutdown(wait=False, cancel_futures=True)
        rep = session.report()
        print("\n\nCall summary:")
        from kavach.fusion.fuse import Assessment
        show(Assessment(**rep["assessment"]))
        html = save_report(rep)
        print(f"Report saved: {html}")
        if args.save_audio and recorded:
            import numpy as np
            import soundfile as sf

            sf.write(html.with_suffix(".wav"), np.concatenate(recorded), SR)
            print(f"Audio saved: {html.with_suffix('.wav')}")
        if not args.auto:
            return


def cmd_report(args) -> None:
    from kavach.engine import KavachEngine

    engine = KavachEngine(asr_size=None)
    engine.report_scam(caller=args.caller, upi=args.upi, note=args.note)
    risk, reason = engine.network_check(args.caller)
    print(f"Reported. Network risk for this caller is now {risk:.2f}: {reason}")


def cmd_ring_map(_args) -> None:
    from kavach.engine import REPORTS, KavachEngine
    from kavach.network.ring_map import save

    engine = KavachEngine(asr_size=None)
    path = save(engine.network, REPORTS / "scam_ring_map.html")
    print(f"Scam-ring map saved: {path}  (open it in a browser)")


def cmd_apps(_args) -> None:
    from kavach.desktop.calls import active_call_app, audio_apps

    print("Apps with audio sessions:", ", ".join(audio_apps()) or "none")
    print("Call in progress:", active_call_app() or "no")


def main(argv: list[str] | None = None) -> None:
    if sys.platform == "win32":
        import os
        os.system("")  # enable ANSI colours in the Windows console
    ap = argparse.ArgumentParser(prog="kavach")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="check a recording or voice note")
    a.add_argument("file")
    a.add_argument("--caller")
    a.add_argument("--asr", default="small", help="whisper size, or 'none'")
    a.set_defaults(func=cmd_analyze)

    g = sub.add_parser("guard", help="live protection for laptop calls")
    g.add_argument("--auto", action="store_true", help="start and stop with WhatsApp / Phone Link calls")
    g.add_argument("--caller")
    g.add_argument("--asr", default="small")
    g.add_argument("--text-every", type=float, default=6.0, help="seconds between transcript updates")
    g.add_argument("--save-audio", action="store_true", help="also save the captured caller audio (for testing)")
    g.set_defaults(func=cmd_guard)

    r = sub.add_parser("report-scam", help="add a scam number / UPI ID to the network")
    r.add_argument("--caller")
    r.add_argument("--upi")
    r.add_argument("--note", default="")
    r.set_defaults(func=cmd_report)

    sub.add_parser("apps", help="list apps playing audio").set_defaults(func=cmd_apps)
    sub.add_parser("ring-map", help="interactive map of scam rings").set_defaults(func=cmd_ring_map)

    args = ap.parse_args(argv)
    if getattr(args, "asr", None) == "none":
        args.asr = None
    args.func(args)


if __name__ == "__main__":
    main()
