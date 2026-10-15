"""Generate labelled call transcripts (scam vs normal) from templates.

Slot values vary per sample and ASR-style noise is added (lowercasing, lost
punctuation, filler words, calls cut off mid-way) so the text looks like a
speech-to-text transcript rather than clean writing.

Run from the project root:  python -m kavach.scam_text.generate
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path

from kavach.scam_text.templates import NORMAL, SCAM, TACTICS

OUT_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "scam_text" / "transcripts.csv"

SLOTS = {
    "officer": ["Sharma", "Verma", "Rathore", "Yadav", "Singh", "Chauhan"],
    "city": ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Lucknow", "Pune", "Kolkata"],
    "agency": ["CBI", "Enforcement Directorate", "TRAI", "Narcotics Bureau"],
    "amount": ["8,500", "15,000", "25,000", "50000", "75,000", "1,20,000", "2,00,000"],
    "fee": ["499", "999", "1,500", "2,000"],
    "bank": ["SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "Bank of Baroda", "PNB"],
    "relation_en": ["Mom", "Dad", "Uncle", "Aunty", "Bhaiya"],
    "relation_hg": ["Mummy", "Papa", "Mama", "Chacha", "Didi"],
    "relation_hi": ["मम्मी", "पापा", "मामा", "चाचा", "दीदी"],
    "name": ["Rahul", "Priya", "Aman", "Neha", "Rohit", "Sneha", "Arjun"],
    "boss": ["Mehta sir", "Kapoor sir", "Iyer sir", "Sharma sir"],
    "company": ["Amazon", "Flipkart", "Swiggy", "Meesho", "Delhivery"],
}
FILLERS = {"en": ["umm", "hello", "yes", "okay", "listen"], "hg": ["haan", "acha", "suno", "hello", "umm"],
           "hi": ["हाँ", "अच्छा", "सुनिए", "हैलो"]}
SAMPLES_PER_SCAM_TEMPLATE = 20
SAMPLES_PER_NORMAL_TEMPLATE = 25


def _upi(rng: random.Random) -> str:
    return f"{rng.choice(SLOTS['name']).lower()}{rng.randint(100, 9999)}@{rng.choice(['ybl', 'okaxis', 'oksbi', 'paytm'])}"


def _fill(text: str, rng: random.Random) -> str:
    values = {k: rng.choice(v) for k, v in SLOTS.items()}
    values["upi"] = _upi(rng)
    return text.format(**values)


def _asr_noise(text: str, lang: str, rng: random.Random) -> str:
    sentences = [s for s in re.split(r"(?<=[.?!।])\s+", text) if s]
    if len(sentences) > 2 and rng.random() < 0.25:  # call snippet cut off
        sentences = sentences[: rng.randint(2, len(sentences) - 1)]
    text = " ".join(sentences)
    if rng.random() < 0.4:
        text = f"{rng.choice(FILLERS[lang])} {text}"
    if rng.random() < 0.5:
        text = re.sub(r"[.,?!।]", "", text)
    if lang != "hi" and rng.random() < 0.6:
        text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def generate(seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for label, groups, per_template in ((1, SCAM, SAMPLES_PER_SCAM_TEMPLATE), (0, NORMAL, SAMPLES_PER_NORMAL_TEMPLATE)):
        for category, templates in groups.items():
            for template_id, lang, text in templates:
                seen = set()
                for _ in range(per_template * 3):
                    if len(seen) == per_template:
                        break
                    sample = _asr_noise(_fill(text, rng), lang, rng)
                    if sample in seen:
                        continue
                    seen.add(sample)
                    rows.append(
                        {
                            "text": sample,
                            "label": label,
                            "category": category,
                            "language": lang,
                            "template_id": template_id,
                            "tactics": "|".join(TACTICS.get(template_id, [])),
                        }
                    )
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"T{i + 1:05d}"
    return rows


def save(rows: list[dict], path: Path = OUT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "label", "category", "language", "template_id", "tactics"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    from collections import Counter

    rows = generate()
    save(rows)
    print(f"{len(rows)} transcripts -> {OUT_PATH}")
    print("label:   ", dict(Counter("scam" if r["label"] else "normal" for r in rows)))
    print("language:", dict(Counter(r["language"] for r in rows)))
    print("\nSamples:")
    for r in rows[:6]:
        print(f"  [{'SCAM' if r['label'] else 'ok  '} {r['language']}] {r['text'][:110]}")
