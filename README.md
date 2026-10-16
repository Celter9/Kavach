# Kavach

Real-time protection against voice-clone scam calls on Windows laptops — WhatsApp Desktop
calls and Phone Link (which routes your real mobile calls through the PC).
SIH 2026 problem statement **SIH26104** (AICTE).

Kavach listens to the **caller's side** of the call (the speaker output, via WASAPI loopback)
and every few seconds combines three signals into one 0–100 risk score with reasons and advice:

| Signal | Question | How | Module |
|---|---|---|---|
| Fake voice | Is the voice AI-generated? | Spectrogram CNN / wav2vec2, trained on ASVspoof 2019 with simulated phone-line audio; distilled into a 0.09M-parameter on-device model | `kavach/voice` |
| Scam tactics | Is the caller manipulating me? | Whisper transcript → tactic tagger: urgency, authority, secrecy, fear, payment, credentials, reward (Hindi, English, Hinglish) | `kavach/asr`, `kavach/scam_text` |
| Scam network | Is this number / UPI ID linked to a scam ring? | Graph of reported numbers, UPI IDs and accounts; Louvain rings, participation coefficient for brokers | `kavach/network` |

The signals cover different moments of a call: the voice check works from the first 1–2 seconds,
while scam tactics usually become clear only after about three quarters of the pitch.
Fusion (`kavach/fusion`) is a transparent noisy-OR of the three.

## Usage

```bash
python -m kavach guard --auto                 # protect WhatsApp / Phone Link calls automatically
python -m kavach guard --caller +919812345678 # start now, with the caller's number known
python -m kavach analyze voice_note.ogg       # check a recording or WhatsApp voice note
python -m kavach report-scam --caller +91... --upi name@bank   # feed the scam network
python -m kavach apps                         # which apps are playing audio
python -m kavach ring-map                     # interactive map of scam rings (HTML)
```

Each call or file check saves a report to `reports/` as JSON and as a readable HTML page
(verdict, reasons, advice, a voice timeline showing when the voice sounded synthetic, and
the transcript with scam tactics highlighted). During `guard`, the caller's number is read
from the Phone Link / WhatsApp window title when it is shown there.
Everything runs on the laptop; no audio leaves the device.

## Data and training

```bash
python -m kavach.data.fetch_asvspoof       # balanced ASVspoof 2019 LA subset (~9k files) via HTTP range requests
python -m kavach.voice.experiments         # trains all voice models and writes models/results_table.md
python -m kavach.scam_text.generate        # synthetic call transcripts with tactic labels
python -m kavach.scam_text.tactics         # tactic tagger + scam scorer
python -m kavach.network.generate          # synthetic scam ecosystem with planted rings
python -m kavach.network.analysis
python -m kavach.data.indic_testset        # evaluate on the team's own Indian-accent clips
```

Evaluation always holds out what a real deployment would not have seen: the 13 ASVspoof attack
types absent from training, and whole transcript templates for the text model.

## Layout

```
kavach/
  voice/      telephony simulator, models, training, EER
  scam_text/  templates, transcript generator, tactic tagger
  asr/        Whisper wrapper
  network/    scam-ring graph
  fusion/     risk score, reasons, advice
  desktop/    loopback capture, call detection
  data/       dataset fetch, Indian test set evaluation
  engine.py   ties it together; __main__.py is the CLI
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```
