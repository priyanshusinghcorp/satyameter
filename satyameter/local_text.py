"""Claim splitting and extractive answers that need no language-model API."""

from __future__ import annotations

import re

_ABBREVIATIONS = (
    r"(?:Dr|Mr|Mrs|Ms|Prof|St|Mt|Jr|Sr|vs|etc|e\.g|i\.e|approx|ca|al|No|Inc|Ltd|Co|"
    r"Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec|[A-Z])"
)
_WORD_RE = re.compile(r"[a-z]+|\d+")
_STOP = {"a", "an", "the", "is", "are", "was", "were", "of", "in", "on", "to", "and", "who",
         "what", "when", "where", "which", "how", "did", "does", "do", "for", "it"}

# LLM replies and Wikipedia extracts often carry non-breaking spaces, soft
# hyphens, and curly quotes that break simple regexes and exact comparisons.
_UNICODE_CLEANUP = str.maketrans({
    "\u2010": "-",  # hyphen
    "\u2011": "-",  # non-breaking hyphen
    "\u2012": "-",  # figure dash
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u2212": "-",  # minus sign
    "\u00a0": " ",  # no-break space
    "\u2009": " ",  # thin space
    "\u202f": " ",  # narrow no-break space
    "\u200b": "",   # zero-width space
    "\ufeff": "",   # byte-order mark
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
})


def normalize_text(text: str) -> str:
    """Replace tricky Unicode spaces, dashes, and smart quotes with ASCII equivalents."""
    return str(text or "").translate(_UNICODE_CLEANUP)


def split_sentences(text: str) -> list[str]:
    protected = re.sub(rf"\b({_ABBREVIATIONS})\.", r"\1<dot>", normalize_text(text))
    parts = re.split(r"(?<=[.!?।])\s+|\n+", protected)
    return [p.replace("<dot>", ".").strip() for p in parts if p.strip()]


def _strip_markdown(text: str) -> str:
    text = re.sub(r"(\*\*|__|`)", "", text)
    text = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", text)
    return text.strip()


def split_claims(answer: str) -> list[str]:
    """One claim per sentence, with a leading pronoun replaced by the opening name."""
    claims: list[str] = []
    subject = ""
    for sentence in split_sentences(answer):
        sentence = _strip_markdown(re.sub(r"^\s*(?:[-*•#>]+|\d+[.)])\s*", "", sentence))
        if len(sentence.split()) < 3 or sentence.endswith("?"):
            continue
        if not claims:
            match = re.match(r"((?:[A-Z][\w'-]*\.?\s+){1,8})", sentence)
            if match and match.group(1).split()[0] not in {"The", "A", "An", "In", "On", "It", "He", "She", "They"}:
                subject = match.group(1).strip()
        elif subject:
            sentence = re.sub(r"^(?:He|She|It|They)\b", subject, sentence)
        claims.append(sentence)
    return claims


def extractive_answer(question: str, hits: list, max_sentences: int = 3) -> str:
    """Quote the retrieved sentences that share the most words with the question."""
    terms = set(_WORD_RE.findall(normalize_text(question).lower())) - _STOP
    ranked = []
    seen: set[str] = set()
    for number, hit in enumerate(hits, start=1):
        title_bonus = 0.5 if terms & set(_WORD_RE.findall(normalize_text(hit.chunk.doc_title).lower())) else 0.0
        for order, sentence in enumerate(split_sentences(hit.chunk.text)):
            norm = " ".join(sentence.lower().split())
            if norm in seen or len(sentence.split()) < 6:
                continue
            words = set(_WORD_RE.findall(norm))
            overlap = len(terms & words)
            if overlap:
                seen.add(norm)
                ranked.append((-(overlap + title_bonus), number, order, sentence))
    ranked.sort()
    return " ".join(f"{sentence} [{number}]" for _, number, _, sentence in ranked[:max_sentences])
