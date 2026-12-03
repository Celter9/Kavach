"""Kavach desktop app: an always-on-top risk widget plus a dashboard window.

  python -m kavach.app

The widget follows live WhatsApp / Phone Link calls (the same Guard loop as
`python -m kavach guard --auto`). The dashboard lists past call reports, checks voice notes,
takes scam reports and opens the scam-ring map. The look lives in widget.html and
dashboard.html (colours at the top of each), so it can be restyled without touching Python.
Closing the dashboard hides it; closing the widget quits Kavach.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import webview

from kavach.engine import REPORTS, KavachEngine, save_report

UI = Path(__file__).resolve().parent
REPORT_NAME = re.compile(r"^call_\d{8}_\d{6}$")
AUDIO_TYPES = ("Audio files (*.wav;*.mp3;*.ogg;*.opus;*.m4a;*.aac;*.flac)", "All files (*.*)")
WIDGET_SIZE = (360, 300)


class App:
    def __init__(self):
        self.engine: KavachEngine | None = None
        self.guard = None
        self.call_app = None
        self.state = {"status": "Starting…", "label": "Loading models", "level": "idle", "risk": None,
                      "detail": "This takes about half a minute", "protecting": False}
        self.widget = self.dashboard = None
        self._quitting = False

    # ---- windows ------------------------------------------------------------
    def run(self) -> None:
        screen = webview.screens[0]
        w, h = WIDGET_SIZE
        self.widget = webview.create_window(
            "Kavach", html=(UI / "widget.html").read_text(encoding="utf-8"), js_api=Api(self),
            width=w, height=h, x=screen.width - w - 24, y=screen.height - h - 72, on_top=True, resizable=False)
        self.dashboard = webview.create_window(
            "Kavach", html=(UI / "dashboard.html").read_text(encoding="utf-8"), js_api=Api(self),
            width=1000, height=760, min_size=(720, 560))
        self.dashboard.events.closing += self._hide_dashboard
        self.widget.events.closed += self.quit
        webview.start(self._start_engine)

    def _hide_dashboard(self):
        if self._quitting:
            return True
        self.dashboard.hide()
        return False  # keep running; the widget's Open button shows it again

    def quit(self):
        self._quitting = True
        if self.guard:
            self.guard.stop()
        try:
            self.dashboard.destroy()
        except Exception:
            pass

    def _push(self) -> None:
        for window, call in ((self.widget, "kavach.update"), (self.dashboard, None)):
            try:
                if call:
                    window.evaluate_js(f"{call}({json.dumps(self.state)})")
                else:
                    window.evaluate_js(f"dashboard.status({json.dumps(self.state['status'])}, "
                                       f"{json.dumps(self.state['protecting'])})")
            except Exception:
                pass  # window not loaded yet; it pulls get_state() when ready

    # ---- engine and guard ------------------------------------------------------
    def _start_engine(self) -> None:
        from kavach.guard import Guard

        self.engine = KavachEngine(asr_size="small")
        self.guard = Guard(self.engine, self._on_event, auto=True)
        threading.Thread(target=self.guard.run, daemon=True).start()

    def _on_event(self, e: dict) -> None:
        kind, s = e["type"], self.state
        if kind == "waiting":
            s.update(status="Protecting · waiting for a call", label="No call", level="idle", risk=None,
                     detail="Kavach starts listening when a WhatsApp or Phone Link call begins",
                     reasons=[], advice=[], transcript="", highlights=[], protecting=True)
        elif kind == "call_started":
            self.call_app = e["app"]
            s.update(status=f"{e['app']} call · listening", label="Listening to the caller", level="green",
                     risk=0, detail=f"Caller {e['caller']}" if e["caller"] else "", reasons=[], advice=[],
                     transcript="", highlights=[])
        elif kind == "update":
            a = e["assessment"]
            mins, secs = divmod(e["elapsed_s"], 60)
            s.update(status=f"{self.call_app} call · {mins}:{secs:02d}", label=a["label"], level=a["level"],
                     risk=a["risk"], reasons=a["reasons"], advice=a["advice"], transcript=e["transcript"],
                     highlights=[h["text"] for h in e["highlights"]], detail="")
        elif kind == "call_ended":
            s.update(status="Call ended · report saved")
            try:
                self.dashboard.evaluate_js("dashboard.refresh()")
            except Exception:
                pass
        elif kind == "stopped":
            s.update(status="Protection stopped", protecting=False)
        self._push()


class Api:
    """Methods the HTML pages call through pywebview.api."""

    def __init__(self, app: App):
        self._app = app

    def get_state(self) -> dict:
        return self._app.state

    def show_dashboard(self) -> None:
        self._app.dashboard.show()
        self._app.dashboard.restore()

    def set_paused(self, paused: bool) -> None:
        guard = self._app.guard
        if guard is None:
            return
        if paused:
            guard.paused.set()
            self._app.state.update(status="Protection paused", protecting=False)
        else:
            guard.paused.clear()
            self._app.state.update(status="Protecting · waiting for a call", protecting=True)
        self._app._push()

    def list_reports(self) -> list[dict]:
        rows = []
        for path in sorted(REPORTS.glob("call_*.json"), reverse=True)[:50]:
            try:
                r = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            a = r.get("assessment", {})
            rows.append({"name": path.stem, "started": r.get("started", ""),
                         "source": Path(r["file"]).name if r.get("file") else (r.get("app") or "call"),
                         "caller": r.get("caller"), "risk": a.get("risk"), "level": a.get("level"),
                         "label": a.get("label")})
        return rows

    def open_report(self, name: str) -> None:
        if not REPORT_NAME.match(name or ""):
            return
        path = REPORTS / f"{name}.html"
        if path.exists():
            webview.create_window(f"Kavach report {name[5:]}", url=path.as_uri(), width=900, height=800)

    def check_file(self) -> dict:
        app = self._app
        if app.engine is None:
            return {"error": "Kavach is still loading - try again in a moment."}
        picked = app.dashboard.create_file_dialog(webview.FileDialog.OPEN, file_types=AUDIO_TYPES)
        if not picked:
            return {"cancelled": True}
        try:
            rep = app.engine.analyze_file(picked[0])
        except ValueError as e:
            return {"error": str(e)}
        html = save_report(rep)
        a = rep["assessment"]
        return {"name": html.stem, "risk": a["risk"], "level": a["level"], "label": a["label"]}

    def report_scam(self, caller: str, upi: str, note: str) -> dict:
        engine = self._app.engine
        caller, upi = (caller or "").strip() or None, (upi or "").strip() or None
        if engine is None:
            return {"error": "Kavach is still loading - try again in a moment."}
        if not caller and not upi:
            return {"error": "Enter a phone number or a UPI ID."}
        engine.report_scam(caller=caller, upi=upi, note=(note or "").strip())
        risk, reason = engine.network_check(caller, upi or "")
        return {"message": f"Reported. Network risk is now {risk:.2f}" + (f": {reason}" if reason else ".")}

    def open_ring_map(self) -> None:
        from kavach.network.ring_map import save

        if self._app.engine is None:
            return
        path = save(self._app.engine.network, REPORTS / "scam_ring_map.html")
        webview.create_window("Kavach scam-ring map", url=path.as_uri(), width=1100, height=800)

    def open_demo(self) -> None:
        path = REPORTS / "demo" / "index.html"
        if path.exists():
            webview.create_window("Kavach demo scenarios", url=path.as_uri(), width=1000, height=800)


def main() -> None:
    App().run()
