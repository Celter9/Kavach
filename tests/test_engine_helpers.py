from kavach.engine import PHONE_RE, UPI_RE, normalise_phone


def test_normalise_phone_variants():
    for raw in ["+91 98123 45678", "9812345678", "+919812345678", "091-9812345678"]:
        assert normalise_phone(raw) == "+919812345678"


def test_extract_upi_and_phone_from_transcript():
    text = "bhai rahul4521@ybl pe bhej do ya 98123 45678 pe call karo"
    assert UPI_RE.findall(text) == ["rahul4521@ybl"]
    assert [normalise_phone(n) for n in PHONE_RE.findall(text)] == ["+919812345678"]


def test_email_like_text_is_not_a_phone():
    assert PHONE_RE.findall("order 12345 shipped") == []
