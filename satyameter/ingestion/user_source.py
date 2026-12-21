"""Turn text supplied by the user into temporary evidence passages."""

from __future__ import annotations

from satyameter.ingestion.chunker import MIN_CHUNK_WORDS, Chunk, chunk_article


def make_user_source_chunks(
    text: str | None,
    *,
    max_chars: int = 20_000,
    max_chunks: int = 32,
) -> list[Chunk]:
    """Chunk reference text for one run without claiming it is independently verified."""
    clean = str(text or "").strip()
    if not clean:
        return []
    if len(clean) > max_chars:
        raise ValueError(f"Source material is too long. Keep it under {max_chars:,} characters.")
    if len(clean.split()) < MIN_CHUNK_WORDS:
        raise ValueError(
            f"Source material needs at least {MIN_CHUNK_WORDS} words to create evidence passages."
        )

    chunks = chunk_article(
        title="User-provided source material",
        url="",
        text=clean,
        slug="user-source",
        max_words=140,
        overlap_words=24,
    )
    if not chunks:
        raise ValueError("Could not split this source material into evidence passages. Add more complete text.")
    if len(chunks) > max_chunks:
        raise ValueError(
            f"Source material creates too many passages. Keep it shorter (maximum {max_chunks} passages)."
        )
    return chunks
