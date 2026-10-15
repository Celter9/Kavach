from kavach.scam_text.generate import generate
from kavach.scam_text.templates import NORMAL, SCAM


def test_every_template_produces_labelled_samples():
    rows = generate(seed=1)
    template_ids = {r["template_id"] for r in rows}
    expected = {t[0] for group in (SCAM, NORMAL) for ts in group.values() for t in ts}
    assert template_ids == expected
    assert {r["label"] for r in rows} == {0, 1}
    assert {r["language"] for r in rows} == {"en", "hg", "hi"}


def test_every_scam_template_has_tactics_and_normal_none():
    from kavach.scam_text.templates import TACTIC_NAMES, TACTICS

    scam_ids = {t[0] for ts in SCAM.values() for t in ts}
    assert set(TACTICS) == scam_ids
    assert all(set(v) <= set(TACTIC_NAMES) and v for v in TACTICS.values())
    assert all(r["tactics"] == "" for r in generate(seed=3) if r["label"] == 0)


def test_no_unfilled_slots():
    assert not any("{" in r["text"] for r in generate(seed=2))
