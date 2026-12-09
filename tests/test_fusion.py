from kavach.fusion.fuse import fuse


def test_no_signals_is_green():
    a = fuse()
    assert a.risk == 0 and a.level == "green" and not a.reasons


def test_clone_plus_scam_script_is_red_with_reasons_and_advice():
    a = fuse(voice=0.9, text=0.95, tactics={"payment": 0.9, "secrecy": 0.8})
    assert a.level == "red" and a.risk >= 90
    assert len(a.reasons) == 2
    assert any("money" in x for x in a.advice) and any("secret" in x for x in a.advice)


def test_single_moderate_signal_is_not_red():
    assert fuse(voice=0.55).level != "red"


def test_voice_alone_is_at_most_suspicious():
    assert fuse(voice=1.0).level == "amber"
    assert fuse(voice=0.65).level == "green" and not fuse(voice=0.65).reasons


def test_crossing_a_low_model_threshold_still_warns():
    assert fuse(voice=0.24, voice_min=0.25).level == "green"
    assert fuse(voice=0.25, voice_min=0.25).level == "amber"
    assert fuse(voice=1.0, voice_min=0.25).level == "amber"


def test_more_evidence_never_lowers_risk():
    assert fuse(voice=0.6, text=0.6).risk >= fuse(voice=0.6).risk
