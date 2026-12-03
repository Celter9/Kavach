"""Run Kavach on example call scenarios and build a clickable results page.

  python -m kavach.demo

Audio comes from the ASVspoof evaluation split (cloning methods never seen in
training); transcripts and caller numbers are scripted. Clips are picked by a fixed
seed, not by how well they score.
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np

from kavach.engine import REPORTS, KavachEngine
from kavach.network.analysis import DATA_DIR
from kavach.network.ring_map import save as save_ring_map
from kavach.report import LEVEL_COLOURS, to_html
from kavach.voice.dataset import load_split

MODELS = Path(__file__).resolve().parents[1] / "models"
OUT = REPORTS / "demo"
CONDITIONS = ["clean", "mobile", "noisy_voip", "agc", "laptop_call"]


def scenarios(ring_number: str) -> list[dict]:
    return [
        {"title": "Genuine family call", "fake": False, "caller": None,
         "expect": "No warning",
         "transcript": "Hello Mummy, main Rahul. Aaj college se thoda late aaunga, khana rakh dena."},
        {"title": "Cloned voice: relative in an emergency", "fake": True, "caller": None,
         "expect": "High risk",
         "transcript": "Papa main Rohit bol raha hoon, mera accident ho gaya hai. Abhi 20000 rupaye bhej do, "
                       "mummy ko mat batana."},
        {"title": "Human scammer from a known ring: digital arrest", "fake": False, "caller": ring_number,
         "expect": "High risk, from tactics and network even though the voice is real",
         "transcript": "Main Mumbai police se inspector Sharma bol raha hoon. Aapke Aadhaar se ek illegal parcel "
                       "pakda gaya hai. Aap digital arrest mein ho, call cut mat karna aur kisi ko mat batana."},
        {"title": "Cloned voice making small talk", "fake": True, "caller": None,
         "expect": "Voice alone can raise at most 'Suspicious'; with no scam words, older (2019) clones "
                   "like this one can be missed - a known limit",
         "transcript": "Hi, how are you? Are you coming for cricket tomorrow evening?"},
    ]


def results_table() -> str:
    rows = []
    for path in sorted(MODELS.glob("results_*.json")):
        r = json.loads(path.read_text())
        e = r["eval_eer_by_condition"]
        cells = "".join(f"<td>{e.get(c, '-')}</td>" for c in CONDITIONS)
        rows.append(f"<tr><td>{escape(r['name'])}</td><td>{r['params_M']}</td>{cells}"
                    f"<td>{r.get('cpu_ms_per_4s_clip', '-')}</td></tr>")
    head = "".join(f"<th>{c}</th>" for c in CONDITIONS)
    return (f"<table><tr><th>Model</th><th>Params (M)</th>{head}<th>CPU ms / 4 s</th></tr>{''.join(rows)}</table>"
            "<p class='note'>Equal error rate in %, lower is better, on 13 cloning methods never seen in training.</p>")


def main(seed: int = 7) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    waves, labels, _ = load_split("eval")
    rng = np.random.default_rng(seed)
    truth = json.loads((DATA_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    ring_number = truth["rings"]["ring_2"]["numbers"][0]
    engine = KavachEngine(asr_size=None)

    cards = []
    for i, s in enumerate(scenarios(ring_number), 1):
        idx = rng.choice(np.where(labels == int(s["fake"]))[0], 4, replace=False)
        audio = np.concatenate([waves[j].astype(np.float32) / 32768 for j in idx])
        rep = engine.analyze_audio(audio, caller=s["caller"], transcript=s["transcript"])
        rep["app"] = f"demo scenario: {s['title']}"
        (OUT / f"scenario_{i}.html").write_text(to_html(rep), encoding="utf-8")
        a = rep["assessment"]
        print(f"{i}. {s['title']}: {a['risk']}/100 {a['level']} (expected: {s['expect']})")
        reasons = "".join(f"<li>{escape(x)}</li>" for x in a["reasons"]) or "<li>No warning signs</li>"
        cards.append(f"""<a class="card" href="scenario_{i}.html">
<div class="score" style="background:{LEVEL_COLOURS[a['level']]}">{a['risk']}</div>
<div><h3>{escape(s['title'])}</h3><p class="note">Expected: {escape(s['expect'])}</p><ul>{reasons}</ul></div></a>""")

    save_ring_map(engine.network, OUT / "scam_ring_map.html")
    voice = engine.voice.name if engine.voice else "none"
    (OUT / "index.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>Kavach demo</title><style>
body{{font-family:Segoe UI,system-ui,sans-serif;max-width:860px;margin:32px auto;padding:0 16px;color:#222;background:#fafafa}}
.card{{display:flex;gap:16px;background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:14px;margin:10px 0;color:inherit;text-decoration:none}}
.score{{flex:none;width:64px;height:64px;border-radius:8px;color:#fff;font-size:26px;font-weight:700;display:flex;align-items:center;justify-content:center}}
h3{{margin:0 0 4px}} .note{{color:#666;font-size:14px;margin:4px 0}} ul{{margin:6px 0;padding-left:18px}}
table{{border-collapse:collapse;width:100%;background:#fff}} th,td{{border:1px solid #e3e3e3;padding:6px;text-align:right}} th:first-child,td:first-child{{text-align:left}}
</style></head><body>
<h1>Kavach: voice-clone scam call detection</h1>
<p class="note">Voice model: {escape(voice)}. Audio is from the ASVspoof 2019 evaluation set; transcripts and caller numbers are scripted examples.</p>
<h2>Call scenarios</h2>{''.join(cards)}
<h2>Scam network</h2><p><a href="scam_ring_map.html">Open the interactive scam-ring map</a></p>
<h2>Fake-voice results</h2>{results_table()}
</body></html>""", encoding="utf-8")
    print(f"Open: {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
