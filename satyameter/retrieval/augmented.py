"""Merge the bundled FAISS index with a small set of freshly fetched chunks."""

from __future__ import annotations

import re

import numpy as np

from satyameter.retrieval.index import Hit

_TOKEN_RE = re.compile(r"[a-z]+|\d+", re.IGNORECASE)


def _token_set(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text)}


def _overlaps_any(text: str, candidates: list[set[str]], threshold: float = 0.70) -> bool:
    tokens = _token_set(text)
    if not tokens:
        return False
    for other in candidates:
        if not other:
            continue
        overlap = len(tokens & other) / max(1, min(len(tokens), len(other)))
        if overlap >= threshold:
            return True
    return False


class AugmentedSearchIndex:
    """Search the saved FAISS index and query-specific live chunks together.

    Only the additional chunks are embedded here. The saved FAISS index stays
    untouched, and the existing embedder is reused so the vectors are
    comparable with the bundled index.
    """

    def __init__(self, base_index, extra_chunks: list, embed_fn=None):
        self.base_index = base_index
        base_chunks = list(getattr(base_index, "chunks", []))
        live_by_title: dict[str, list[set[str]]] = {}
        for chunk in extra_chunks:
            live_by_title.setdefault(chunk.doc_title.casefold(), []).append(_token_set(chunk.text))

        # Live Wikipedia fetches are capped (e.g. first 24 chunks), whereas bundled
        # articles often have 100+ chunks. Only suppress bundled chunks that the
        # live fetch actually overlaps, so deeper sections stay searchable.
        self._suppressed_ids: set[str] = set()
        self.chunks = []
        for chunk in base_chunks:
            live_tokens = live_by_title.get(chunk.doc_title.casefold())
            if live_tokens and _overlaps_any(chunk.text, live_tokens):
                self._suppressed_ids.add(chunk.chunk_id)
                continue
            self.chunks.append(chunk)

        known_ids = {chunk.chunk_id for chunk in self.chunks}
        self.extra_chunks = [
            chunk for chunk in extra_chunks
            if chunk.chunk_id not in known_ids
        ]
        self.chunks.extend(self.extra_chunks)
        self._embed = embed_fn or getattr(base_index, "_embed", None)
        self._satyameter_lexical_index = None

        if self.extra_chunks and self._embed is None:
            raise ValueError("The base index does not expose an embedding function.")

        if self.extra_chunks:
            vectors = np.asarray(
                self._embed([chunk.embed_text for chunk in self.extra_chunks]),
                dtype="float32",
            )
            if vectors.ndim != 2 or vectors.shape[0] != len(self.extra_chunks):
                raise ValueError("The embedder returned an invalid live-chunk matrix.")
            if not np.isfinite(vectors).all():
                raise ValueError("Live evidence embeddings contain invalid values.")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            self._extra_vectors = vectors / np.maximum(norms, 1e-12)
        else:
            self._extra_vectors = np.empty((0, 0), dtype="float32")

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")
        if k < 1:
            raise ValueError("k must be at least 1.")
        if not self.extra_chunks:
            return self.base_index.search(query, k=k)

        base_hits = [
            hit for hit in self.base_index.search(query, k=max(k * 4, k))
            if hit.chunk.chunk_id not in self._suppressed_ids
        ]
        query_vector = np.asarray(self._embed([query]), dtype="float32")
        if query_vector.ndim != 2 or query_vector.shape[0] != 1:
            raise ValueError("The embedder returned an invalid query vector.")
        query_norm = np.linalg.norm(query_vector, axis=1, keepdims=True)
        query_vector = query_vector / np.maximum(query_norm, 1e-12)
        if query_vector.shape[1] != self._extra_vectors.shape[1]:
            raise ValueError("Live evidence and query embeddings have different dimensions.")

        live_scores = self._extra_vectors @ query_vector[0]
        live_count = min(max(k * 2, k), len(self.extra_chunks))
        live_ids = np.argsort(-live_scores)[:live_count]

        merged: dict[str, Hit] = {}
        for hit in base_hits:
            merged[hit.chunk.chunk_id] = hit
        for idx in live_ids:
            chunk = self.extra_chunks[int(idx)]
            score = float(live_scores[int(idx)])
            old = merged.get(chunk.chunk_id)
            if old is None or score > old.score:
                merged[chunk.chunk_id] = Hit(chunk=chunk, score=score, rank=0)

        ranked = sorted(merged.values(), key=lambda item: item.score, reverse=True)[:k]
        return [Hit(item.chunk, item.score, rank) for rank, item in enumerate(ranked, start=1)]
