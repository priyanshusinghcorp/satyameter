from __future__ import annotations

import numpy as np
import pytest
import requests

from satyameter.ingestion.live_wikipedia import fetch_live_wikipedia_chunks
from satyameter.ingestion.chunker import Chunk
from satyameter.retrieval.augmented import AugmentedSearchIndex
from satyameter.retrieval.index import Hit


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code
        self.headers = {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self):
        self.calls = []

    def get(self, url, *, params, headers, timeout):
        self.calls.append((url, params, headers, timeout))
        if params.get("list") == "search":
            return FakeResponse({
                "query": {"search": [{"title": "Penicillin"}, {"title": "Alexander Fleming"}]}
            })
        return FakeResponse({
            "query": {"pages": [
                {
                    "title": "Penicillin",
                    "fullurl": "https://en.wikipedia.org/wiki/Penicillin",
                    "extract": (
                        "Penicillin is a group of antibiotics originally obtained from fungi. "
                        "Alexander Fleming discovered penicillin in 1928 after observing the "
                        "antibacterial properties of a mould. The discovery led to the development "
                        "of antibiotics that changed modern medicine."
                    ),
                }
            ]}
        })


def test_live_wikipedia_search_uses_one_request_per_title_and_creates_cited_chunks():
    session = FakeSession()
    chunks = fetch_live_wikipedia_chunks("Who discovered penicillin?", session=session)

    assert len(session.calls) == 3  # one search, then one per title
    assert all("exchars" not in call[1] for call in session.calls)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert chunks
    assert chunks[0].doc_title == "Penicillin"
    assert chunks[0].url == "https://en.wikipedia.org/wiki/Penicillin"
    assert "1928" in chunks[0].text
    assert "Satyameter/1.0" in session.calls[0][2]["User-Agent"]
    assert session.calls[0][3] == 12


def test_live_wikipedia_returns_empty_for_blank_query_without_network_call():
    session = FakeSession()
    assert fetch_live_wikipedia_chunks("  ", session=session) == []
    assert session.calls == []


def test_live_wikipedia_surfaces_http_errors_for_ui_fallback():
    class BrokenSession:
        def get(self, *args, **kwargs):
            return FakeResponse({}, status_code=429)

    with pytest.raises(requests.HTTPError):
        fetch_live_wikipedia_chunks("an API request", session=BrokenSession())


class BaseIndex:
    def __init__(self):
        self.chunks = []
        self._embed = self.embed

    @staticmethod
    def embed(texts):
        output = []
        for text in texts:
            lower = text.lower()
            output.append([1.0, 0.0] if "penicillin" in lower else [0.0, 1.0])
        return np.asarray(output, dtype="float32")

    def search(self, query, k=5):
        return []


def test_augmented_index_searches_live_chunks_without_changing_the_base_index():
    base = BaseIndex()
    chunk = Chunk(
        "live-penicillin-0001", "Penicillin", "https://en.wikipedia.org/wiki/Penicillin",
        "Discovery", 0,
        "Alexander Fleming discovered penicillin in 1928 after observing a mould.",
    )
    augmented = AugmentedSearchIndex(base, [chunk])

    hits = augmented.search("Who discovered penicillin?", k=3)
    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == chunk.chunk_id
    assert hits[0].score == pytest.approx(1.0)
    assert base.chunks == []
    assert len(augmented.chunks) == 1
