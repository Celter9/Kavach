from kavach.desktop.caller_id import caller_from_titles
from kavach.report import to_html


def test_caller_from_window_titles():
    assert caller_from_titles(["Phone Link", "Call with +91 98123 45678"]) == "+919812345678"
    assert caller_from_titles(["WhatsApp", "Mummy"]) is None


def test_report_html_highlights_and_escapes():
    report = {
        "assessment": {"risk": 92, "level": "red", "label": "High risk", "signals": {},
                       "reasons": ["Scam tactics: asks for money"], "advice": ["Do not send money."]},
        "transcript": "abhi <b>bhej</b> do",
        "highlights": [{"tactic": "urgency", "start": 0, "end": 4, "text": "abhi"}],
        "voice_windows": [{"start_s": 0, "end_s": 4, "fake_prob": 0.9}],
        "caller": "+919812345678", "duration_s": 4,
    }
    html = to_html(report)
    assert "92/100" in html and "<mark" in html and "&lt;b&gt;" in html
