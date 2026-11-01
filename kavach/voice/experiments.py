"""Run the full set of voice-detector experiments and build the results table.

  python -m kavach.voice.experiments            # train everything (skips finished runs)
  python -m kavach.voice.experiments --table    # just print the table

Each run answers one question for the report:
  cnn_clean      what happens on phone calls if you train only on clean audio?
  cnn_phone      does phone-channel augmentation fix it?        (improvement A)
  w2v_phone      how good is a large pretrained model?           (teacher)
  student_plain  how good is a tiny model trained on its own?
  student_kd     does learning from the teacher help the tiny model? (improvement B)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"

RUNS = [
    ("cnn_clean", ["--model", "cnn", "--no-augment", "--epochs", "20"]),
    # first phone-augmented version: line effects only, no room echo or gain control.
    # Kept for comparison; it raised false alarms on a real laptop loopback capture.
    ("cnn_phone_noagc", None),
    ("cnn_phone", ["--model", "cnn", "--epochs", "20"]),
    ("w2v_phone", ["--model", "w2v", "--epochs", "6", "--batch", "8"]),
    ("student_plain", ["--model", "student", "--epochs", "25"]),
    ("student_kd", ["--model", "student", "--epochs", "25", "--batch", "16",
                    "--teacher", str(MODELS / "w2v_phone.pt")]),
]


def run_all() -> None:
    for name, args in RUNS:
        if args is None:
            continue
        if (MODELS / f"results_{name}.json").exists():
            print(f"skip {name} (already done)", flush=True)
            continue
        if "--teacher" in args and not (MODELS / "w2v_phone.pt").exists():
            print(f"skip {name} (teacher not trained)", flush=True)
            continue
        print(f"\n=== {name} ===", flush=True)
        for attempt in (1, 2):  # unattended runs: a transient GPU/RAM failure gets one retry
            subprocess.run([sys.executable, "-m", "kavach.voice.train", "--name", name, *args], cwd=ROOT, check=False)
            if (MODELS / f"results_{name}.json").exists():
                break
            print(f"{name} failed on attempt {attempt}", flush=True)


def table() -> str:
    rows = []
    for name, _ in RUNS:
        path = MODELS / f"results_{name}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        e, ew = r["eval_eer_by_condition"], r["early_warning_eer_mobile"]
        rows.append(f"| {name} | {r['params_M']} | {e['clean']} | {e['landline']} | {e['mobile']} | "
                    f"{e['noisy_voip']} | {e.get('agc', '-')} | {e.get('laptop_call', '-')} | "
                    f"{ew['1s']} / {ew['2s']} / {ew['3s']} / {ew['4s']} | {r['cpu_ms_per_4s_clip']} |")
    head = ("| Model | Params (M) | EER clean | EER landline | EER mobile | EER noisy VoIP | EER AGC | "
            "EER laptop call | Early warning EER 1s/2s/3s/4s (mobile) | CPU ms per 4s |\n"
            "|---|---|---|---|---|---|---|---|---|---|")
    note = "\nEER in %, lower is better, on ASVspoof 2019 LA eval attacks never seen in training."
    return head + "\n" + "\n".join(rows) + note


if __name__ == "__main__":
    if "--table" not in sys.argv:
        run_all()
    out = table()
    print(out)
    (MODELS / "results_table.md").write_text(out, encoding="utf-8")
