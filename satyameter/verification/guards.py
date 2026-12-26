"""Deterministic checks that stop a model from approving unsupported claims or
flagging off-topic passages as contradictions.

NLI models (especially the small TextCNN) can give high entailment to a claim with a
wrong year or a wrong name, and DeBERTa can output high contradiction on long passages
that talk about something slightly different. These rules can only withdraw a verdict,
never grant one.
"""

from __future__ import annotations

import re

from satyameter.local_text import normalize_text

# Match words, or numbers (preserving a leading minus sign only when it starts
# the token, so date ranges like 1932-1941 still split into two positive years).
_WORD_RE = re.compile(r"[^\W\d_]+|(?<![\w.])-\d+(?:\.\d+)?|\d+(?:\.\d+)?", re.UNICODE)
_IGNORE = {
    "a", "an", "the", "in", "on", "at", "of", "to", "for", "from", "by", "with", "and", "or",
    "he", "she", "it", "they", "his", "her", "its", "their", "this", "that", "these", "those",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "as", "after",
    "before", "during", "when", "where", "who", "what", "which", "there", "also", "however",
    "not", "no", "never", "than", "then", "into", "about", "over", "under", "between",
    "non", "sub", "pre", "post", "semi", "multi",
}
_COMMON_STARTERS = {
    "humans", "people", "scientists", "researchers", "splitting", "water",
    "temperature", "modern", "early", "later", "today", "currently", "several",
    "many", "most", "some", "both", "each", "every", "much", "around", "nearly",
    "approximately", "generally", "usually", "often", "sometimes", "although",
    "because", "since", "while", "therefore", "according", "within", "without",
    "total", "average", "roughly", "about", "during", "through", "across",
}
_DEMONYM_PAIRS = {
    "china": "chinese", "chinese": "china",
    "japan": "japanese", "japanese": "japan",
    "britain": "british", "british": "britain",
    "france": "french", "french": "france",
    "germany": "german", "german": "germany",
    "india": "indian", "indian": "india",
    "russia": "russian", "russian": "russia",
    "england": "english", "english": "england",
    "scotland": "scottish", "scottish": "scotland",
    "ireland": "irish", "irish": "ireland",
    "greece": "greek", "greek": "greece",
    "spain": "spanish", "spanish": "spain",
    "italy": "italian", "italian": "italy",
    "poland": "polish", "polish": "poland",
    "nepal": "nepalese", "nepalese": "nepal",
    "tibet": "tibetan", "tibetan": "tibet",
    "egypt": "egyptian", "egyptian": "egypt",
    "rome": "roman", "roman": "rome",
}


def _clean_numbers(text: str) -> str:
    # Remove grouping commas in both Western (1,000,000) and Indian (1,00,000) formats.
    return re.sub(r"(?<=\d),(?=\d)", "", normalize_text(text))


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(_clean_numbers(text))


def _normalize_number(token: str) -> str:
    """Turn '100.0' into '100' and '8848.50' into '8848.5' while keeping sign."""
    if "." not in token:
        return token
    stripped = token.rstrip("0").rstrip(".")
    return "0" if stripped in ("", "-0") else stripped


def _is_number(token: str) -> bool:
    return bool(token) and (token[0].isdigit() or (token[0] == "-" and len(token) > 1 and token[1].isdigit()))


def _same_word(word: str, evidence: set[str]) -> bool:
    if word in evidence:
        return True
    pair = _DEMONYM_PAIRS.get(word)
    if pair and pair in evidence:
        return True
    # Tolerate simple inflections: India/Indian, discover/discovered, split/splitting.
    if len(word) >= 5 and any(other.startswith(word[:5]) for other in evidence):
        return True
    # Also catch shorter words with regular endings (city/cities, rock/rocks, die/died).
    if len(word) >= 4:
        for suffix in ("es", "ed", "ing", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                stem = word[: -len(suffix)]
                if stem in evidence or any(other.startswith(stem) and len(other) <= len(stem) + 3 for other in evidence):
                    return True
    return False


def _content_words(words: list[str]) -> list[str]:
    out = []
    for word in words:
        lower = word.lower()
        if lower in _IGNORE:
            continue
        if _is_number(word):
            out.append(_normalize_number(word))
        elif len(word) > 2:
            out.append(lower)
    return out


def support_problem(claim: str, evidence_text: str) -> str:
    """Return why this passage cannot support the claim, or '' if nothing is wrong."""
    claim_words = _words(claim)
    raw_evidence = {word.lower() for word in _words(evidence_text)}
    evidence = {
        _normalize_number(w) if _is_number(w) else w
        for w in raw_evidence
    }

    missing_numbers = []
    for word in claim_words:
        if not _is_number(word):
            continue
        normalized = _normalize_number(word)
        digits = normalized.lstrip("-")
        if len(digits) < 2 and not normalized.startswith("-"):
            continue
        if normalized not in evidence:
            missing_numbers.append(word)
    if missing_numbers:
        return "The number or date " + ", ".join(missing_numbers) + " is not in the evidence."

    names = [
        w for idx, w in enumerate(claim_words)
        if w[0].isupper()
        and w.lower() not in _IGNORE
        and len(w) > 1
        and not (
            idx == 0
            and w.lower() in _COMMON_STARTERS
            and (len(claim_words) == 1 or not claim_words[1][0].isupper())
        )
    ]
    missing_names = [w for w in names if not _same_word(w.lower(), evidence)]
    if names and len(missing_names) * 2 > len(names):
        return "Key names are not in the evidence: " + ", ".join(missing_names) + "."

    content = [w.lower() for w in claim_words if w.lower() not in _IGNORE and not _is_number(w) and len(w) > 2]
    if content and sum(_same_word(w, evidence) for w in content) / len(content) < 0.25:
        return "The passage shares almost no wording with the claim."
    return ""


def contradiction_problem(claim: str, evidence_text: str) -> str:
    """Return why a passage is too off-topic to contradict the claim, or '' if relevant.

    Real contradictions share the subject/predicate (e.g. same person or topic,
    different year/number/object). Long Wikipedia chunks often trigger high
    contradiction scores simply because they discuss a different event or person.
    """
    claim_words = _words(claim)
    content = _content_words(claim_words)
    # Leave very short claims (including simple unit tests) to the NLI model.
    if len(content) < 3:
        return ""
    evidence = {
        _normalize_number(w) if _is_number(w) else w.lower()
        for w in _words(evidence_text)
    }
    # If the claim names a specific person/entity (e.g. "Ashoka" or "Fleming"),
    # a passage that does not even mention one of those names is about someone else.
    names = [
        w for idx, w in enumerate(claim_words)
        if w[0].isupper()
        and w.lower() not in _IGNORE
        and len(w) > 1
        and not (
            idx == 0
            and w.lower() in _COMMON_STARTERS
            and (len(claim_words) == 1 or not claim_words[1][0].isupper())
        )
    ]
    matched = sum(_same_word(w, evidence) for w in content)
    ratio = matched / len(content)
    # If a claim names a specific entity (e.g. "Ashoka" or "Marie Curie") and the
    # passage does not mention it, require stronger overlap on the remaining words
    # (so "Alexander Fleming discovered penicillin" still contradicts "Marie Curie
    # discovered penicillin", while an unrelated article about non-violence cannot
    # contradict a claim about Ashoka).
    if names and not any(_same_word(w.lower(), evidence) for w in names):
        if ratio < 0.50:
            return "The passage does not mention " + ", ".join(names) + "."
    if ratio < 0.35:
        return "The passage does not cover enough of the claim's subject to confirm a contradiction."
    return ""
