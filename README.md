# Kavach

Real-time protection against voice-clone scam calls on Windows laptops — WhatsApp Desktop
calls and Phone Link (which routes your real mobile calls through the PC).
SIH 2026 problem statement **SIH26104** (AICTE).

Kavach listens to the **caller's side** of the call (the speaker output, via WASAPI loopback)
and every few seconds combines three signals into one 0–100 risk score with reasons and advice:

| Signal | Question | How | Module |
|---|---|---|---|
| Fake voice | Is the voice AI-generated? | 0.62M-parameter log-mel CNN trained on ASVspoof 2019 with simulated phone-call audio (compared against wav2vec 2.0 and a distilled 0.09M student) | `kavach/voice` |
| Scam tactics | Is the caller manipulating me? | Whisper transcript → tactic tagger: urgency, authority, secrecy, fear, payment, credentials, reward (Hindi, English, Hinglish) | `kavach/asr`, `kavach/scam_text` |
| Scam network | Is this number / UPI ID linked to a scam ring? | Graph of reported numbers, UPI IDs and accounts; Louvain rings, participation coefficient for brokers | `kavach/network` |

The signals cover different moments of a call: the voice check gives a useful signal after 2–3
seconds, while scam tactics usually become clear only after about three quarters of the pitch.
Fusion (`kavach/fusion`) is a transparent noisy-OR of the three.

## Results so far

| Check | Result |
|---|---|
| Fake voice (EER on 13 ASVspoof attacks unseen in training, simulated mobile call) | 39.2% trained on clean audio → **8.5%** with phone-call augmentation; 13 ms per 4 s of audio on CPU |
| Scam tactics (F1 on transcript templates unseen in training) | **0.96** overall, 0.94 on Hindi; 0.91 from the first 75% of a call |
| Scam network (synthetic network with planted answers) | All 6 rings recovered (ARI 1.0); participation coefficient finds 2/2 brokers, betweenness 0/2 |
| Live laptop capture (dataset clips played through the speakers) | 0/15 genuine clips flagged, 13/15 cloned clips caught |

**Not yet done:** testing on real WhatsApp / Phone Link calls, and on Indian-accent voices.
Scam transcripts and the scam network are synthetic.

## Usage

**Desktop app:** double-click `Kavach.bat` (or run `python -m kavach.app`). A small always-on-top
widget shows the live risk, reasons, advice and highlighted transcript during WhatsApp / Phone
Link calls; its *Open* button shows the dashboard with past call reports, voice-note checks,
scam reporting and the scam-ring map. Closing the dashboard hides it; closing the widget quits.
The look is in `kavach/app/widget.html` and `kavach/app/dashboard.html` (colours at the top).

**Command line:**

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

The default fake-voice model is the pretrained
[eliya/forensics_0.3B_base_deepfake_classifier](https://huggingface.co/eliya/forensics_0.3B_base_deepfake_classifier)
(WavLM-large + AASIST, CC-BY-NC-4.0, non-commercial). Put `model.py`, `config.json` and
`checkpoint_epoch_5.safetensors` (1.27 GB) from that repo in `models/eliya_wavlm_base/`. It is the
only model we tested that warns on ElevenLabs v3 voices while keeping real voices (a Hindi podcast,
a vlog, real WhatsApp calls) green. Fallbacks, in order: the same author's
[xlsr_wild](https://huggingface.co/eliya/forensics_0.3B_xlsr_wild_deepfake_classifier) model in
`models/eliya_xlsr_wild/` (misses ElevenLabs v3), then our own `cnn_phone` (flags some real Indian
voices as fake).
