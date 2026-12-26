"""Split an answer into atomic, self-contained factual claims using the LLM."""

from __future__ import annotations

import json
import logging
import re

from satyameter.llm.base import LLMClient
from satyameter.local_text import normalize_text, split_claims

NOT_FOUND_MARKER = "could not find this in the knowledge base"
MAX_CLAIMS = 15
logger = logging.getLogger(__name__)
CITATION_RE = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")

SYSTEM_PROMPT = """You break an answer into atomic factual claims for fact-checking.
Rules:
- Each claim is ONE self-contained statement of fact.
- Replace pronouns and vague references ("he", "it", "the company") with the full name, using the question for context.
- Split compound sentences (for example "born in X in 1879") into separate claims.
- Keep numbers, dates and names exactly as written.
- Ignore citation markers like [1], opinions, hedges, and statements about the passages themselves.
- Output ONLY a JSON array of strings. No explanation, no markdown.

Example
Question: Who discovered penicillin?
Answer: Alexander Fleming, a Scottish physician, discovered it in 1928 [2].
Output: ["Alexander Fleming discovered penicillin.", "Alexander Fleming was a Scottish physician.", "Penicillin was discovered in 1928."]"""


def strip_citations(text: str) -> str:
    return CITATION_RE.sub("", text).strip()


def normalize_claim_text(text: str) -> str:
    """Clean Unicode quirks and fix compact month/day strings from extraction."""
    claim = " ".join(normalize_text(text).split())
    months = (
        "January|February|March|April|May|June|July|August|September|"
        "October|November|December"
    )
    claim = re.sub(rf"\b({months})(\d{{1,2}})\b", r"\1 \2", claim, flags=re.IGNORECASE)
    return claim.strip()


def _strip_code_fence(raw: str) -> str:
    text = raw.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def parse_claims(raw: str) -> list[str]:
    """Parse the model's reply into a clean, de-duplicated list of claims."""
    claims: list[str] = []
    match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, list):
                claims = [str(item) for item in data if isinstance(item, (str, int, float))]
        except json.JSONDecodeError:
            claims = []
    stripped = _strip_code_fence(raw)
    if not claims and ("[" in stripped and stripped.lstrip().startswith("[") or raw.lstrip().startswith("```")):
        # A reply cut off by the token limit: keep only the complete strings.
        for quoted in re.findall(r'"(?:[^"\\]|\\.)*"(?=\s*[,\]])', stripped):
            try:
                claims.append(json.loads(quoted))
            except json.JSONDecodeError:
                continue
    elif not claims and not re.search(r"\[\s*\]", stripped):  # fallback: bullet / numbered lines
        for line in raw.splitlines():
            line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip().strip('",')
            if len(line.split()) >= 3:
                claims.append(line)
    seen: set[str] = set()
    cleaned: list[str] = []
    for claim in claims:
        claim = normalize_claim_text(strip_citations(claim))
        key = claim.lower()
        if claim and key not in seen:
            seen.add(key)
            cleaned.append(claim)
    return cleaned


def extract_claims_with_notices(
    question: str, answer: str, llm: LLMClient | None
) -> tuple[list[str], list[str]]:
    """Return (claims, notices). Works with or without a language model."""
    if not answer.strip() or NOT_FOUND_MARKER in answer.lower():
        return [], []
    notices: list[str] = []
    claims: list[str] = []
    reply = ""
    llm_failed = False
    if llm is not None:
        user = f"Question: {question}\nAnswer: {strip_citations(answer)}\nOutput:"
        try:
            reply = llm.generate(SYSTEM_PROMPT, user, temperature=0.0, max_tokens=4096)
            claims = parse_claims(reply)
        except Exception as exc:  # rate limit, bad key, network
            llm_failed = True
            logger.warning("Claim extraction failed: %s", exc)
    explicitly_empty = _strip_code_fence(reply) == "[]"
    if not claims and not explicitly_empty:
        claims = [normalize_claim_text(c) for c in split_claims(strip_citations(answer))]
        if llm is None:
            reason = "no language model was configured"
        elif llm_failed:
            reason = "the language model call failed"
        else:
            reason = "the language model reply could not be parsed as claims"
        notices.append(
            f"Claims were split sentence by sentence because {reason}. "
            "Short sentences with one fact each give the best results."
        )
    if len(claims) > MAX_CLAIMS:
        notices.append(f"Only the first {MAX_CLAIMS} of {len(claims)} claims were checked.")
    return claims[:MAX_CLAIMS], notices


def extract_claims(question: str, answer: str, llm: LLMClient | None) -> list[str]:
    """Return atomic claims from an answer. Empty if the answer says 'not found'."""
    return extract_claims_with_notices(question, answer, llm)[0]
