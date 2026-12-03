"""Kavach command line.

  python -m kavach analyze voice_note.ogg [--caller +919812345678]
  python -m kavach guard [--auto] [--caller +91...]     live protection for laptop calls
  python -m kavach report-scam --caller +91... [--upi name@bank]
  python -m kavach apps                                   which apps are playing audio now
"""
from __future__ import annotations

import argparse
import sys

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
    import threading
    import time

    from kavach.engine import KavachEngine
    from kavach.fusion.fuse import Assessment
    from kavach.guard import Guard

    def on_event(e: dict) -> None:
        kind = e["type"]
        if kind == "waiting":
            print("Waiting for a WhatsApp or Phone Link call...", flush=True)
        elif kind == "call_started":
            if e["app"] != "manual":
                print(f"\n{e['app']} call detected - listening to the caller.")
            if e["caller"]:
                print(f"Caller: {e['caller']}")
            print(f"Listening on: {e['device']}")
        elif kind == "device_changed":
            print(f"\nAudio device changed - now listening on: {e['device']}")
        elif kind == "caller_found":
            print(f"\nCaller: {e['caller']}")
        elif kind == "update":
            show(Assessment(**e["assessment"]), compact=True)
        elif kind == "call_ended":
            print("\n\nCall summary:")
            show(Assessment(**e["report"]["assessment"]))
            print(f"Report saved: {e['report_path']}")
            if e["audio_path"]:
                print(f"Audio saved: {e['audio_path']}")

    engine = KavachEngine(asr_size=args.asr)
    guard = Guard(engine, on_event, auto=args.auto, caller=args.caller, text_every=args.text_every,
                  save_audio=args.save_audio)
    print("Kavach is guarding this laptop's calls. Ctrl+C to stop.")
    threading.Thread(target=guard.run, daemon=True).start()
    # poll a flag with sleep: a Ctrl+C that interrupts Thread.join can make it return early
    try:
        while not guard.finished:
            time.sleep(0.5)
    except KeyboardInterrupt:
        guard.stop()  # ends the current call cleanly, so its report is still saved
        deadline = time.time() + 30
        while not guard.finished and time.time() < deadline:
            time.sleep(0.2)
        print("Stopped.")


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
    from kavach.desktop.caller_id import call_window_titles, detect_caller
    from kavach.desktop.calls import active_call_app, audio_apps

    print("Apps with audio sessions:", ", ".join(audio_apps()) or "none")
    print("Call in progress:", active_call_app() or "no")
    # run this during a call to see what WhatsApp / Phone Link show, and whether a number can be read
    for proc, title in call_window_titles():
        print(f"Call-app window: {proc}: {title!r}")
    print("Caller number found:", detect_caller() or "none")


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
