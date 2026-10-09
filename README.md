# Kavach

Real-time detection of voice-clone scam calls. SIH 2026 problem statement **SIH26104** (AICTE).

Every few seconds of call audio goes through three checks plus a network layer, fused into one 0–100 risk score:

| Module | Question | Approach |
|---|---|---|
| `kavach/voice` | Is the voice machine-generated? | wav2vec2 / WavLM fine-tuned on ASVspoof; spectrogram CNN baseline |
| `kavach/speaker` | Is it really the claimed caller? | SpeechBrain ECAPA-TDNN voiceprints vs saved contacts |
| `kavach/asr` + `kavach/scam_text` | Does it follow a scam script? | Whisper transcript → multilingual classifier (Hindi, English, Hinglish) |
| `kavach/network` | Is the caller linked to a known scam ring? | NetworkX graph of numbers / UPI IDs / accounts; Louvain rings, centrality |
| `kavach/fusion` | Overall risk | Logistic regression over the module outputs |

## Layout

```
kavach/     core Python package (one subpackage per module)
backend/    FastAPI service
frontend/   React web app (live mic, risk meter, scam-ring graph)
data/       datasets (not committed)
models/     trained weights (not committed)
notebooks/  experiments
tests/
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Training runs on a local RTX 4050 (6 GB); Kaggle is the fallback for larger fine-tunes.
