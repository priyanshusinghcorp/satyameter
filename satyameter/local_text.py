"""Claim splitting and extractive answers that need no language-model API."""

from __future__ import annotations

import re

_ABBREVIATIONS = r"(?:Dr|Mr|Mrs|Ms|Prof|St|Mt|Jr|Sr|vs|etc|e\.g|i\.e|approx|No|[A-Z])"
_WORD_RE = re.compile(r"[a-z]+|\d+")
_STOP = {"a", "an", "the", "is", "are", "was", "were", "of", "in", "on", "to", "and", "who",
         "what", "when", "where", "which", "how", "did", "does", "do", "for", "it"}


def split_sentences(text: str) -> list[str]:
    protected = re.sub(rf"\b({_ABBREVIATIONS})\.", r"\1<dot>", str(text))
    parts = re.split(r"(?<=[.!?।])\s+|\n+", protected)
    return [p.replace("<dot>", ".").strip() for p in parts if p.strip()]


def split_claims(answer: str) -> list[str]:
    """One claim per sentence, with a leading pronoun replaced by the opening name."""
    claims: list[str] = []
    subject = ""
    for sentence in split_sentences(answer):
        sentence = re.sub(r"^\s*(?:[-*•#>]+|\d+[.)])\s*", "", sentence).replace("**", "")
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
    terms = set(_WORD_RE.findall(question.lower())) - _STOP
    ranked = []
    for number, hit in enumerate(hits, start=1):
        for order, sentence in enumerate(split_sentences(hit.chunk.text)):
            words = set(_WORD_RE.findall(f"{sentence}".lower()))
            score = len(terms & words)
            if score and len(sentence.split()) >= 6:
                ranked.append((-score, number, order, sentence))
    ranked.sort()
    return " ".join(f"{sentence} [{number}]" for _, number, _, sentence in ranked[:max_sentences])
