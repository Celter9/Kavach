"""The Kavach engine: one place that turns call audio into a risk assessment.

  engine = KavachEngine()
  report = engine.analyze_file("voice_note.ogg", caller="+919812345678")   # a recording
  session = engine.new_session(caller=...)                                 # a live call
  session.add_audio(window_4s); session.add_transcript(text); session.assess()
"""
from __future__ import annotations

import csv
import json
import re
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from kavach.fusion.fuse import Assessment, fuse
from kavach.network.analysis import DATA_DIR as NETWORK_DIR
from kavach.network.analysis import ScamNetwork, _read_csv
from kavach.scam_text.tactics import TacticTagger
from kavach.voice.dataset import fit_length
from kavach.voice.models import build
from kavach.voice.vad import is_voice

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
USER_REPORTS = ROOT / "data" / "user_reports.csv"
SR = 16_000
WINDOW_S, HOP_S = 4.0, 2.0
PRETRAINED_VOICE_MODELS = ["eliya_wavlm_base", "eliya_xlsr_wild"]  # preferred when downloaded (voice/eliya.py)
VOICE_MODELS = ["cnn_phone", "student_kd", "cnn_phone_noagc"]  # our own models; first one found is used
# How the voice score is summarised during a call, and the score needed before it counts as evidence.
# "last5" = mean of the last 5 speech windows; "call" = mean of all speech windows so far (at least
# MIN_CALL_WINDOWS). eliya_wavlm_base, call mean >= 0.25: two ElevenLabs v3 recordings warned during
# the call, 0% of updates on 5 real recordings (podcast, vlog, 3 WhatsApp calls). eliya_xlsr_wild could
# not separate ElevenLabs v3 from the real vlog at any threshold. cnn_phone needs 0.7 for 88% of
# simulated fake calls and still warned 26-59% of the time on the podcast and calls.
VOICE_RULES = {"eliya_wavlm_base": ("call", 0.25), "eliya_xlsr_wild": ("last5", 0.6)}
DEFAULT_VOICE_RULE = ("last5", 0.7)
MIN_CALL_WINDOWS = 4  # about 8-10 s of speech before a call-average voice score is used

UPI_RE = re.compile(r"\b[a-z0-9._-]{2,}@[a-z]{2,}\b", re.I)
PHONE_RE = re.compile(r"(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}\b")


def _decode_with_av(path: str | Path) -> tuple[np.ndarray, int]:
    """m4a/aac/mp4 and other formats libsndfile can't read, via PyAV's bundled FFmpeg."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        chunks = [f.to_ndarray().reshape(-1) for frame in container.decode(stream)
                  for f in resampler.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(chunks).reshape(-1, 1) if chunks else np.zeros((0, 1), np.float32), SR


def load_audio(path: str | Path) -> np.ndarray:
    """Load wav, flac, ogg/opus (WhatsApp voice notes), mp3, m4a or aac as 16 kHz mono."""
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        try:
            audio, sr = _decode_with_av(path)
        except Exception as e:
            raise ValueError(f"Can't read {Path(path).name} as audio") from e
    audio = audio.mean(axis=1)
    if sr != SR:
        audio = resample_poly(audio, SR, sr).astype(np.float32)
    return audio


def normalise_phone(text: str) -> str:
    digits = re.sub(r"\D", "", text)[-10:]
    return f"+91{digits}" if len(digits) == 10 else text


class VoiceDetector:
    def __init__(self, name: str | None = None, device: str | None = None):
        from kavach.voice import eliya

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        pretrained = name if name in eliya.VARIANTS else None
        if name is None:
            pretrained = next((n for n in PRETRAINED_VOICE_MODELS if eliya.available(n)), None)
        if pretrained:
            self._eliya = eliya.EliyaDetector(pretrained, self.device)
            self.name, self.score = self._eliya.name, self._eliya.score
            self.aggregate, self.threshold = VOICE_RULES.get(self.name, DEFAULT_VOICE_RULE)
            return
        candidates = [name] if name else VOICE_MODELS
        found = next((n for n in candidates if (MODELS / f"{n}.pt").exists()), None)
        if found is None:
            raise FileNotFoundError(f"no trained voice model in {MODELS} (looked for {candidates})")
        meta = json.loads((MODELS / f"results_{found}.json").read_text())
        self.name = found
        self.aggregate, self.threshold = VOICE_RULES.get(found, DEFAULT_VOICE_RULE)
        self.model = build(meta["model"]).to(self.device).eval()
        self.model.load_state_dict(torch.load(MODELS / f"{found}.pt", map_location=self.device))

    @torch.no_grad()
    def score(self, window: np.ndarray) -> float:
        x = fit_length(window.astype(np.float32), int(WINDOW_S * SR), None)
        logit = self.model(torch.from_numpy(x).unsqueeze(0).to(self.device))
        return float(torch.sigmoid(logit.float())[0])


class CallSession:
    """Accumulates evidence over a live call."""

    def __init__(self, engine: "KavachEngine", caller: str | None, app: str | None):
        self.engine, self.caller, self.app = engine, caller, app
        self.started = time.time()
        self.voice_scores: list[float] = []
        self.voice_windows: list[dict] = []  # when in the call each window was heard, and its score
        self.transcript: list[str] = []
        self.timeline: list[dict] = []
        self.whole_clip = False  # set for a finished recording rather than a live call

    def add_audio(self, window: np.ndarray, at_s: float | None = None) -> float | None:
        """Score one window; windows that are mostly not speech are skipped (returns None)."""
        if self.engine.voice is None or not is_voice(window):
            return None
        p = self.engine.voice.score(window)
        self.voice_scores.append(p)
        end = at_s if at_s is not None else time.time() - self.started
        self.voice_windows.append({"start_s": round(max(0.0, end - len(window) / SR), 1),
                                   "end_s": round(end, 1), "fake_prob": round(p, 3)})
        return p

    def add_transcript(self, text: str) -> None:
        if text:
            self.transcript.append(text)

    def voice_summary(self) -> float | None:
        """The voice score fusion sees, summarised as the voice model's rule says (VOICE_RULES)."""
        scores = self.voice_scores
        if not scores:
            return None
        if self.whole_clip:  # a finished recording: the average over the whole clip
            return float(np.mean(scores))
        if self.engine.voice.aggregate == "call":
            return float(np.mean(scores)) if len(scores) >= MIN_CALL_WINDOWS else None
        return float(np.mean(scores[-5:]))  # last five windows: steady, reacts within ~10 s

    def assess(self) -> tuple[Assessment, dict]:
        voice = self.voice_summary()
        text_info = self.engine.analyze_text(" ".join(self.transcript)) if self.transcript else None
        net, net_reason = self.engine.network_check(self.caller, " ".join(self.transcript))
        assessment = fuse(
            voice=voice,
            voice_min=self.engine.voice.threshold if self.engine.voice else None,
            text=text_info["scam_score"] if text_info else None,
            network=net if net > 0 else None,
            tactics=text_info["tactics"] if text_info else None,
            network_reason=net_reason,
        )
        self.timeline.append({"t": round(time.time() - self.started, 1), "risk": assessment.risk})
        return assessment, (text_info or {})

    def report(self) -> dict:
        assessment, text_info = self.assess()
        return {
            "app": self.app, "caller": self.caller,
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started)),
            "duration_s": round(time.time() - self.started, 1),
            "assessment": asdict(assessment),
            "transcript": " ".join(self.transcript),
            "highlights": text_info.get("highlights", []),
            "voice_windows": self.voice_windows,
            "timeline": self.timeline,
            "voice_model": self.engine.voice.name if self.engine.voice else None,
        }


class KavachEngine:
    def __init__(self, voice_model: str | None = None, asr_size: str | None = "small"):
        try:
            self.voice = VoiceDetector(voice_model)
        except FileNotFoundError as e:
            print(f"[kavach] voice check disabled: {e}")
            self.voice = None
        self.tagger = TacticTagger()
        self.asr = None
        if asr_size:
            from kavach.asr.transcriber import Transcriber
            self.asr = Transcriber(asr_size)
        self.reload_network()

    # --- network ---------------------------------------------------------
    def reload_network(self) -> None:
        complaints = _read_csv(NETWORK_DIR / "complaints.csv")
        if USER_REPORTS.exists():
            complaints += _read_csv(USER_REPORTS)
        self.network = ScamNetwork(complaints, _read_csv(NETWORK_DIR / "transactions.csv"))

    def network_check(self, caller: str | None, transcript: str = "") -> tuple[float, str | None]:
        best = (0.0, None)
        upis = UPI_RE.findall(transcript)
        numbers = ([normalise_phone(caller)] if caller else []) + [normalise_phone(n) for n in PHONE_RE.findall(transcript)]
        for number in numbers:
            best = max(best, self.network.network_risk(number=number), key=lambda r: r[0])
        for upi in upis:
            best = max(best, self.network.network_risk(upi=upi.lower()), key=lambda r: r[0])
        return best[0], best[1] if best[0] > 0 else None

    def report_scam(self, caller: str | None = None, upi: str | None = None, note: str = "") -> None:
        """Add a user's scam report to the network so future calls from the same ring are flagged."""
        new = not USER_REPORTS.exists()
        USER_REPORTS.parent.mkdir(parents=True, exist_ok=True)
        with open(USER_REPORTS, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["complaint_id", "date", "caller_number", "upi_id",
                                              "scam_type", "cloned_voice", "amount_inr"])
            if new:
                w.writeheader()
            w.writerow({"complaint_id": f"U{int(time.time())}", "date": time.strftime("%Y-%m-%d"),
                        "caller_number": normalise_phone(caller) if caller else f"unknown-{int(time.time())}",
                        "upi_id": (upi or f"unknown-{int(time.time())}@na").lower(),
                        "scam_type": note or "user_report", "cloned_voice": "", "amount_inr": ""})
        self.reload_network()

    # --- text ------------------------------------------------------------
    def analyze_text(self, text: str) -> dict:
        return self.tagger.analyze(text)

    # --- whole recordings -------------------------------------------------
    def analyze_audio(self, audio: np.ndarray, caller: str | None = None, transcript: str | None = None) -> dict:
        session = self.new_session(caller=caller, app="file")
        win, hop = int(WINDOW_S * SR), int(HOP_S * SR)
        starts = range(0, max(1, len(audio) - win + 1), hop)
        for s in starts:
            chunk = audio[s:s + win]
            session.add_audio(chunk, at_s=(s + len(chunk)) / SR)
        if transcript is None and self.asr is not None:
            transcript = self.asr.transcribe(audio)["text"]
        session.add_transcript(transcript or "")
        session.whole_clip = True  # a finished recording: average over the whole clip
        rep = session.report()
        rep["duration_s"] = round(len(audio) / SR, 1)
        return rep

    def analyze_file(self, path: str | Path, caller: str | None = None) -> dict:
        rep = self.analyze_audio(load_audio(path), caller=caller)
        rep["file"] = str(path)
        return rep

    def new_session(self, caller: str | None = None, app: str | None = None) -> CallSession:
        return CallSession(self, caller, app)


def save_report(report: dict) -> Path:
    """Save the report as JSON and as a readable HTML page; returns the HTML path."""
    from kavach.report import to_html

    REPORTS.mkdir(exist_ok=True)
    stem = REPORTS / f"call_{time.strftime('%Y%m%d_%H%M%S')}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    html = stem.with_suffix(".html")
    html.write_text(to_html(report), encoding="utf-8")
    return html
