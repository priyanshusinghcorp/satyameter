"""Fetch a small, query-specific set of Wikipedia articles for live checking.

The bundled corpus is useful for repeatable project tests, but it cannot cover
 every question. This module adds a polite, small live-search fallback without
 changing the saved FAISS index.
"""

from __future__ import annotations

from contextlib import nullcontext
import logging
import os
from urllib.parse import quote

import requests

from satyameter.ingestion.chunker import Chunk, chunk_article
from satyameter.ingestion.wikipedia import API_URL, slugify

logger = logging.getLogger(__name__)

DEFAULT_MAX_PAGES = 3
MAX_EXTRACT_CHARS = 28_000
REQUEST_TIMEOUT_SECONDS = 12


def _user_agent() -> str:
    """Identify the app clearly when it requests public Wikimedia data."""
    contact = os.getenv("WIKI_CONTACT", "")
    suffix = f"; contact: {contact}" if contact else ""
    return f"Satyameter/1.0 (https://github.com/priyanshusinghcorp/satyameter{suffix})"


def fetch_live_wikipedia_chunks(
    query: str,
    *,
    max_pages: int = DEFAULT_MAX_PAGES,
    session: requests.Session | None = None,
) -> list[Chunk]:
    """Search Wikipedia and return chunks from a few matching pages.

    Two sequential requests are made: one search request and one batched page
    extract request. Network failures are raised so the caller can clearly
    report that only the bundled corpus was used.
    """
    clean_query = " ".join(str(query or "").split())[:400]
    if not clean_query:
        return []
    if not 1 <= int(max_pages) <= 5:
        raise ValueError("max_pages must be between 1 and 5.")

    headers = {"User-Agent": _user_agent(), "Accept": "application/json"}
    ctx = nullcontext(session) if session is not None else requests.Session()
    with ctx as client:
        search_response = client.get(
            API_URL,
            params={
                "action": "query",
                "list": "search",
                "srsearch": clean_query,
                "srnamespace": 0,
                "srlimit": int(max_pages),
                "format": "json",
                "formatversion": 2,
            },
            headers=headers,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        search_response.raise_for_status()
        search_data = search_response.json()
        search_rows = search_data.get("query", {}).get("search", [])
        titles = [str(row.get("title", "")).strip() for row in search_rows if row.get("title")]
        titles = list(dict.fromkeys(titles))[: int(max_pages)]
        if not titles:
            return []

        chunks: list[Chunk] = []
        pages: list[dict] = []
        # One request per title: the API returns only one full-article extract at a
        # time. The full extract is fetched and truncated locally.
        for wanted in titles:
            extract_response = client.get(
                API_URL,
                params={
                    "action": "query",
                    "prop": "extracts|info",
                    "explaintext": 1,
                    "exsectionformat": "wiki",
                    "inprop": "url",
                    "redirects": 1,
                    "titles": wanted,
                    "format": "json",
                    "formatversion": 2,
                },
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            extract_response.raise_for_status()
            for page in extract_response.json().get("query", {}).get("pages", []):
                title = str(page.get("title", "")).strip()
                text = str(page.get("extract", "")).strip()
                if (
                    not title or not text or page.get("missing")
                    or any(title == seen.get("title") for seen in pages)
                ):
                    continue
                pages.append(page)
                url = str(page.get("fullurl") or (
                    "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))
                ))
                page_chunks = chunk_article(
                    title=title,
                    url=url,
                    text=text[:MAX_EXTRACT_CHARS],
                    slug=f"live-{slugify(title)}",
                    max_words=140,
                    overlap_words=24,
                )
                # Keep the live payload compact enough for a Streamlit Cloud request.
                chunks.extend(page_chunks[:24])

    logger.info(
        "Live Wikipedia lookup for %r returned %s pages and %s chunks.",
        clean_query, len(pages), len(chunks),
    )
    return chunks
