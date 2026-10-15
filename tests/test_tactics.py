from kavach.scam_text.tactics import CueFeatures, cue_spans


def test_cue_spans_prefer_longest_overlap():
    spans = cue_spans("your card is blocked", ["fear"])
    assert [s["text"] for s in spans] == ["blocked"]


def test_cue_spans_cover_hindi_and_hinglish():
    assert [s["text"] for s in cue_spans("abhi paise bhej do, kisi ko mat batana", ["urgency", "payment", "secrecy"])] \
        == ["abhi", "bhej", "kisi ko mat"]
    assert [s["text"] for s in cue_spans("अभी OTP बता दीजिए", ["urgency", "credentials"])] == ["अभी", "OTP"]


def test_cue_features_count_per_tactic():
    row = CueFeatures().transform(["tell me the otp right now"]).toarray()[0]
    assert row.sum() >= 2
