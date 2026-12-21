import pytest

from satyameter.ingestion.user_source import make_user_source_chunks


SOURCE_TEXT = (
    "Alexander Fleming discovered penicillin in 1928 after observing that a mould "
    "inhibited bacterial growth. The discovery became an important step in the "
    "development of antibiotics and modern medicine."
)


def test_user_source_text_is_split_into_temporary_evidence_chunks():
    chunks = make_user_source_chunks(SOURCE_TEXT)
    assert chunks
    assert chunks[0].doc_title == "User-provided source material"
    assert chunks[0].url == ""
    assert "1928" in chunks[0].text


def test_user_source_text_is_optional():
    assert make_user_source_chunks("   ") == []


def test_user_source_text_rejects_very_short_material():
    with pytest.raises(ValueError, match="at least 15 words"):
        make_user_source_chunks("A short source.")


def test_user_source_text_has_a_character_limit():
    with pytest.raises(ValueError, match="too long"):
        make_user_source_chunks(SOURCE_TEXT, max_chars=20)


def test_user_source_text_rejects_an_excessive_number_of_passages():
    long_text = " ".join(
        ["This source sentence contains enough words to form a passage for testing purposes."] * 50
    )
    with pytest.raises(ValueError, match="too many passages"):
        make_user_source_chunks(long_text, max_chars=20_000, max_chunks=1)
