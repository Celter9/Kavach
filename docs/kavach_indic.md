# Recording the Kavach-Indic test set

Public deepfake datasets are almost entirely studio English. This small set tests Kavach on
Indian accents, Hindi and Hinglish, and phone-quality audio — the conditions it is built for.

## Consent first
Only record people who agree, and only clone the voices of those same people, for testing.
Do not clone anyone else's voice. Keep the files out of git (`data/` is ignored).

## Real clips → `data/kavach_indic/real/`
- 4–6 speakers, about 10 clips each, 5–10 seconds per clip.
- Mix English, Hindi and Hinglish. Read short call-like lines, e.g. "Papa, aaj late aaunga" or
  "Your parcel is at the gate".
- Record on a phone or laptop mic in a normal room. Some clips over an actual WhatsApp call
  (recorded on the receiving laptop) are especially valuable.
- Name files `<speaker>_<n>.wav`, e.g. `rayyan_01.wav`.

## Cloned clips → `data/kavach_indic/fake/`
- Clone each speaker from one of their real clips with an open-source tool such as XTTS-v2
  (Coqui TTS), which supports Hindi and English.
- Generate the same kind of lines, about 10 per speaker, named `<speaker>_<n>.wav`.
- Optional: play some fakes through a speaker and re-record them, the way a scammer's audio
  reaches a call.

## Evaluate
```bash
python -m kavach.data.indic_testset
```
It reports the voice detector's EER on these clips, clean and through each simulated phone condition.
