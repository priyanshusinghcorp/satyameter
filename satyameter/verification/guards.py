"""Deterministic checks that stop a model from approving an obviously unsupported claim.

NLI models (especially the small TextCNN) can give high entailment to a claim with a
wrong year or a wrong name. These rules can only withdraw support, never grant it.
"""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[^\W\d_]+|\d+(?:\.\d+)?", re.UNICODE)
_IGNORE = {
    "a", "an", "the", "in", "on", "at", "of", "to", "for", "from", "by", "with", "and", "or",
    "he", "she", "it", "they", "his", "her", "its", "their", "this", "that", "these", "those",
    "is", "are", "was", "were", "be", "been", "has", "have", "had", "as", "after", "before",
    "during", "when", "where", "who", "what", "which", "there", "also", "however",
}


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(re.sub(r"(?<=\d),(?=\d{3})", "", text))


def _same_word(word: str, evidence: set[str]) -> bool:
    if word in evidence:
        return True
    # Tolerate simple inflections: India/Indian, discover/discovered.
    return len(word) >= 5 and any(other.startswith(word[:5]) for other in evidence)


def support_problem(claim: str, evidence_text: str) -> str:
    """Return why this passage cannot support the claim, or '' if nothing is wrong."""
    claim_words = _words(claim)
    evidence = {word.lower() for word in _words(evidence_text)}

    missing_numbers = [
        word for word in claim_words
        if word[0].isdigit() and len(word) >= 2 and word not in evidence
    ]
    if missing_numbers:
        return "The number or date " + ", ".join(missing_numbers) + " is not in the evidence."

    names = [w for w in claim_words if w[0].isupper() and w.lower() not in _IGNORE and len(w) > 1]
    missing_names = [w for w in names if not _same_word(w.lower(), evidence)]
    if names and len(missing_names) * 2 > len(names):
        return "Key names are not in the evidence: " + ", ".join(missing_names) + "."

    content = [w.lower() for w in claim_words if w.lower() not in _IGNORE and len(w) > 2]
    if content and sum(_same_word(w, evidence) for w in content) / len(content) < 0.25:
        return "The passage shares almost no wording with the claim."
    return ""
