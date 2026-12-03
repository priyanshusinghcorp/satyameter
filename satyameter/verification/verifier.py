"""Claim-level verification: Supported / Contradicted / Not Found, plus answer-level scores."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace
from enum import Enum

from satyameter.ingestion.chunker import Chunk
from satyameter.verification.claims import extract_claims
from satyameter.verification.nli import NLIScores


NEGATION_RE = re.compile(r"\b(never|not|no|none|neither|nor|cannot)\b|n't\b", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z]+|\d+", re.IGNORECASE)
STOPWORDS = {
    "a", "an", "the", "on", "at", "to", "by", "of", "and", "in", "was",
    "is", "are", "were", "be", "been", "being", "did", "does", "do", "what",
    "when", "where", "who", "which", "that", "this", "it", "its", "for", "from",
    "with", "as", "how", "much", "many", "about", "into", "after", "before",
}
MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}
# Lightweight lexical equivalents help date/event claims retrieve passages whose
# wording differs from the claim (e.g. "returned" vs. "splashdown"). These
# equivalents only affect candidate retrieval; NLI still makes the verdict.
TERM_ALIASES = {
    "return": {"return", "returned", "returning", "splashdown", "splashed", "recovered", "recovery"},
    "returned": {"return", "returned", "returning", "splashdown", "splashed", "recovered", "recovery"},
    "returning": {"return", "returned", "returning", "splashdown", "splashed", "recovered", "recovery"},
    "splashdown": {"return", "returned", "returning", "splashdown", "splashed", "recovered", "recovery"},
    "launched": {"launch", "launched", "launching", "liftoff", "lifted"},
    "launch": {"launch", "launched", "launching", "liftoff", "lifted"},
    "landed": {"land", "landed", "landing", "touchdown"},
    "landing": {"land", "landed", "landing", "touchdown"},
}


def is_negated(claim: str) -> bool:
    """True if the claim asserts an absence ('never', 'did not'...)."""
    return bool(NEGATION_RE.search(claim))


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(text)}


def _query_terms(claim: str) -> list[str]:
    """Keep informative words, dates and numbers; discard grammatical glue."""
    terms = []
    seen = set()
    for token in TOKEN_RE.findall(claim.lower()):
        if token in STOPWORDS or (len(token) == 1 and not token.isdigit()) or token in seen:
            continue
        seen.add(token)
        terms.append(token)
    return terms


def _claim_date(claim: str):
    """Extract a month/day/year constraint without treating unrelated dates as matches."""
    text = claim.lower().replace("–", "-").replace("—", "-")
    month_pattern = "|".join(sorted(MONTHS, key=len, reverse=True))
    match = re.search(
        rf"\b({month_pattern})\s*(?:(\d{{1,2}})\s*-\s*)?(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(\d{{4}}))?\b",
        text,
    )
    if match:
        return match.group(1), match.group(3), match.group(4)
    # Also accept day-month-year wording (e.g. 24 July 1969).
    match = re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s*({month_pattern})(?:,?\s*(\d{{4}}))?\b",
        text,
    )
    if match:
        return match.group(2), match.group(1), match.group(3)
    return None


def _date_match_score(claim_date, haystack_text: str) -> float:
    """Return 1.0 for the exact date, 0.75 for month/day without the year."""
    month, day, year = claim_date
    normalized = haystack_text.lower().replace("–", "-").replace("—", "-")
    month_day = re.search(
        rf"\b{re.escape(month)}\s*(?:(?:\d{{1,2}})\s*-\s*)?{re.escape(day)}(?:st|nd|rd|th)?\b",
        normalized,
    )
    if not month_day:
        # Day-month form.
        month_day = re.search(
            rf"\b{re.escape(day)}(?:st|nd|rd|th)?\s*{re.escape(month)}\b",
            normalized,
        )
    if not month_day:
        return 0.0
    if not year:
        return 1.0
    nearby = normalized[month_day.start():month_day.end() + 12]
    return 1.0 if re.search(rf"\b{re.escape(year)}\b", nearby) else 0.75


def lexical_relevance(claim: str, chunk: Chunk) -> float:
    """Weighted query-term coverage with month/day/year matching as one fact."""
    terms = _query_terms(claim)
    if not terms:
        return 0.0
    full_text = f"{chunk.doc_title} {chunk.section} {chunk.text}"
    haystack = _tokens(full_text)
    earned = 0.0
    total = 0.0

    date_constraint = _claim_date(claim)
    date_terms = set()
    if date_constraint:
        month, day, year = date_constraint
        date_terms.update({month, day})
        if year:
            date_terms.add(year)
        # One grouped date weight prevents (for example) "July 20" and
        # "December 24" from incorrectly satisfying "July 24".
        date_weight = 1.5 + 2.0 + (2.0 if year else 0.0)
        total += date_weight
        earned += date_weight * _date_match_score(date_constraint, full_text)

    for term in terms:
        if term in date_terms:
            continue
        weight = 2.0 if term.isdigit() else (1.5 if term in MONTHS else 1.0)
        total += weight
        if term in haystack:
            earned += weight
            continue
        aliases = TERM_ALIASES.get(term, set())
        if aliases and haystack.intersection(aliases):
            earned += weight * 0.75
    return earned / total if total else 0.0


def _candidate_pool(claim: str, index, answer_hits: list | None, claim_k: int):
    """Merge semantic, lexical and answer-context hits before choosing NLI passages."""
    pool_size = max(20, claim_k * 5)
    records: dict[str, dict] = {}

    # Semantic search is useful for paraphrases, but a small top-k can miss an
    # exact date-bearing chunk. Oversample before the final evidence cap.
    for hit in index.search(claim, k=pool_size):
        records[hit.chunk.chunk_id] = {
            "chunk": hit.chunk, "dense_score": float(hit.score), "source": "claim",
        }

    for hit in answer_hits or []:
        current = records.get(hit.chunk.chunk_id)
        if current is None:
            records[hit.chunk.chunk_id] = {
                "chunk": hit.chunk, "dense_score": float(hit.score), "source": "answer",
            }
        elif current["dense_score"] is None:
            current["dense_score"] = float(hit.score)

    # A corpus-wide lexical pass guarantees that exact names/dates are not
    # discarded solely because their embedding rank is lower than a broad topic
    # passage. The corpus is small (about five thousand chunks), so this scan is
    # inexpensive compared with running the two NLI models.
    all_chunks = getattr(index, "chunks", None)
    if all_chunks:
        lexical_hits = sorted(
            ((lexical_relevance(claim, chunk), chunk) for chunk in all_chunks),
            key=lambda pair: pair[0],
            reverse=True,
        )
        for lexical_score, chunk in lexical_hits[:pool_size]:
            if lexical_score <= 0:
                continue
            records.setdefault(
                chunk.chunk_id,
                {"chunk": chunk, "dense_score": None, "source": "lexical"},
            )

    ranked = []
    for record in records.values():
        chunk = record["chunk"]
        lexical_score = lexical_relevance(claim, chunk)
        dense_score = record["dense_score"]
        if dense_score is None:
            combined = lexical_score
        else:
            # FAISS uses cosine similarity. Normalize its [-1, 1] range before
            # blending with lexical coverage; lexical weight is intentionally
            # substantial for dates, names and numeric facts.
            dense_normalized = max(0.0, min(1.0, (dense_score + 1.0) / 2.0))
            combined = 0.60 * lexical_score + 0.40 * dense_normalized
        ranked.append((combined, lexical_score, record["source"], chunk))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def _adjacent_context(index, primary: Chunk, claim: str, max_neighbors: int = 1) -> list[Chunk]:
    """Add nearby same-section chunks when they supply date/event context."""
    all_chunks = getattr(index, "chunks", None)
    if not all_chunks or max_neighbors <= 0:
        return []
    neighbors = [
        chunk for chunk in all_chunks
        if chunk.chunk_id != primary.chunk_id
        and chunk.doc_title == primary.doc_title
        and chunk.section == primary.section
        and 0 < abs(chunk.chunk_index - primary.chunk_index) <= 2
    ]
    neighbors.sort(
        key=lambda chunk: (
            lexical_relevance(claim, chunk),
            -abs(chunk.chunk_index - primary.chunk_index),
        ),
        reverse=True,
    )
    selected = []
    word_count = len(primary.text.split())
    for neighbor in neighbors:
        relevance = lexical_relevance(claim, neighbor)
        if relevance < 0.12:
            continue
        neighbor_words = len(neighbor.text.split())
        # Keep a context window comfortably below the NLI token limit.
        if word_count + neighbor_words > 210:
            continue
        selected.append(neighbor)
        word_count += neighbor_words
        if len(selected) >= max_neighbors:
            break
    return sorted(selected, key=lambda chunk: chunk.chunk_index)


class Status(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    NOT_FOUND = "NOT_FOUND"


@dataclass(frozen=True)
class Thresholds:
    """Shared decision thresholds used by every verifier mode.

    Optional legacy CNN fields remain for compatibility with older callers.
    New runs use the same thresholds for all verifier components.
    """

    entail: float = 0.55
    contradict: float = 0.90
    entail_ceiling: float = 0.20
    cnn_entail: float | None = None
    cnn_contradict: float | None = None
    cnn_entail_ceiling: float | None = None


@dataclass(frozen=True)
class EvidenceScore:
    chunk: Chunk
    scores: NLIScores
    source: str  # "claim", "answer", or "lexical"
    context_chunks: list[Chunk] = field(default_factory=list)
    model_scores: dict[str, NLIScores] = field(default_factory=dict)
    retrieval_score: float | None = None
    lexical_score: float | None = None

    @property
    def premise(self) -> str:
        """NLI premise with nearby same-section context, primary chunk first."""
        chunks = [self.chunk, *self.context_chunks]
        return "\n\n".join(chunk.embed_text for chunk in chunks)


@dataclass(frozen=True)
class ClaimVerdict:
    claim: str
    status: Status
    best: EvidenceScore | None
    evidence: list[EvidenceScore] = field(default_factory=list)


def order_evidence_for_display(verdict: ClaimVerdict) -> list[EvidenceScore]:
    """Put the evidence that determined the verdict first in the UI.

    Retrieval rank and NLI decision strength are different rankings. Showing
    retrieval order first can make a SUPPORTED verdict look inconsistent when
    an early retrieved passage is neutral but a later passage entails the claim.
    """
    if not verdict.evidence:
        return []
    if verdict.status is Status.CONTRADICTED:
        score = lambda item: item.scores.contradiction
    else:
        # For SUPPORTED this is the strongest entailment; for NOT_FOUND it is
        # the best candidate, even though it did not reach the support threshold.
        score = lambda item: item.scores.entailment
    return sorted(
        verdict.evidence,
        key=lambda item: (item is verdict.best, score(item)),
        reverse=True,
    )


@dataclass(frozen=True)
class Verification:
    question: str
    answer: str
    verdicts: list[ClaimVerdict]
    faithfulness: float | None
    contradiction_rate: float | None
    coverage: float | None
    latency_s: float
    deberta_support_rate: float | None = None
    textcnn_support_rate: float | None = None


def decide(evidence: list[EvidenceScore], t: Thresholds) -> tuple[Status, EvidenceScore | None]:
    """Use the NLI scores and selected thresholds to label the claim.

    In the combined mode, the scores are the 50/50 average of DeBERTa and
    TextCNN. The separate model scores are kept for checking the result.
    """
    if not evidence:
        return Status.NOT_FOUND, None

    best_entail = max(evidence, key=lambda e: e.scores.entailment)
    if best_entail.scores.entailment >= t.entail:
        return Status.SUPPORTED, best_entail

    best_contra = max(evidence, key=lambda e: e.scores.contradiction)
    if (
        best_contra.scores.contradiction >= t.contradict
        and best_entail.scores.entailment <= t.entail_ceiling
    ):
        return Status.CONTRADICTED, best_contra
    return Status.NOT_FOUND, best_entail


def summarize(verdicts: list[ClaimVerdict]) -> tuple[float | None, float | None, float | None]:
    total = len(verdicts)
    if total == 0:
        return None, None, None
    supported = sum(v.status is Status.SUPPORTED for v in verdicts)
    contradicted = sum(v.status is Status.CONTRADICTED for v in verdicts)
    return supported / total, contradicted / total, (supported + contradicted) / total


def _model_support_rate(
    verdicts: list[ClaimVerdict], model_name: str, thresholds: Thresholds
) -> float | None:
    model_verdicts = []
    for verdict in verdicts:
        model_evidence = [
            replace(item, scores=item.model_scores[model_name], model_scores={})
            for item in verdict.evidence
            if model_name in item.model_scores
        ]
        status, best = decide(model_evidence, thresholds)
        model_verdicts.append(ClaimVerdict(verdict.claim, status, best, model_evidence))
    return summarize(model_verdicts)[0]


def _combined_support_rates(
    verdicts: list[ClaimVerdict], thresholds: Thresholds
) -> tuple[float | None, float | None]:
    has_components = any(
        "DeBERTa" in item.model_scores and "TextCNN" in item.model_scores
        for verdict in verdicts for item in verdict.evidence
    )
    if not has_components:
        return None, None
    return (
        _model_support_rate(verdicts, "DeBERTa", thresholds),
        _model_support_rate(verdicts, "TextCNN", thresholds),
    )



def rethreshold(result: Verification, thresholds: Thresholds) -> Verification:
    """Update the claim labels using the scores already saved in the result."""
    verdicts = []
    for verdict in result.verdicts:
        status, best = decide(verdict.evidence, thresholds)
        verdicts.append(ClaimVerdict(verdict.claim, status, best, verdict.evidence))

    faithfulness, contradiction_rate, coverage = summarize(verdicts)
    deberta_rate, textcnn_rate = _combined_support_rates(verdicts, thresholds)
    if deberta_rate is not None and textcnn_rate is not None:
        faithfulness = 0.5 * deberta_rate + 0.5 * textcnn_rate

    return replace(
        result,
        verdicts=verdicts,
        faithfulness=faithfulness,
        contradiction_rate=contradiction_rate,
        coverage=coverage,
        deberta_support_rate=deberta_rate,
        textcnn_support_rate=textcnn_rate,
    )


def verify_claim(
    claim: str,
    index,
    nli,
    thresholds: Thresholds = Thresholds(),
    answer_hits: list | None = None,
    claim_k: int = 3,
    max_evidence: int = 8,
) -> ClaimVerdict:
    """Verify one claim with hybrid retrieval and adjacent context windows.

    Semantic retrieval handles paraphrases; a corpus-wide lexical pass protects
    exact names, dates and numbers; nearby same-section chunks preserve context
    that was separated by chunking. NLI still makes the final status decision.
    """
    ranked = _candidate_pool(claim, index, answer_hits, claim_k)

    # Chunks up to two indexes apart are not necessarily overlapping: the
    # sentence-aware chunker can emit several distinct facts in that window.
    # Only suppress near-identical text; keep adjacent chunks as independent
    # NLI candidates so a precise fact cannot be hidden inside a long premise.
    selected = []
    for combined_score, lexical_score, source, chunk in ranked:
        tokens = _tokens(chunk.text)
        is_duplicate = False
        for prior_chunk, *_ in selected:
            if prior_chunk.doc_title != chunk.doc_title or prior_chunk.section != chunk.section:
                continue
            prior_tokens = _tokens(prior_chunk.text)
            overlap = len(tokens & prior_tokens) / max(1, min(len(tokens), len(prior_tokens)))
            if overlap >= 0.82:
                is_duplicate = True
                break
        if is_duplicate:
            continue
        selected.append((chunk, source, combined_score, lexical_score))
        if len(selected) >= max_evidence:
            break

    evidence_inputs = []
    for chunk, source, combined_score, lexical_score in selected:
        # Score this chunk on its own plus one compact neighbouring context when
        # useful. Nearby chunks are also scored independently, so a precise fact
        # cannot disappear inside the combined context window.
        context_chunks = _adjacent_context(index, chunk, claim)
        evidence_inputs.append((chunk, context_chunks, source, combined_score, lexical_score))

    pairs = [
        ("\n\n".join(part.embed_text for part in [chunk, *context]), claim)
        for chunk, context, _source, _combined, _lexical in evidence_inputs
    ]
    if hasattr(nli, "predict_with_components"):
        scores, component_details = nli.predict_with_components(pairs)
    else:
        scores = nli.predict(pairs)
        component_details = [{} for _ in scores]
    evidence = [
        EvidenceScore(
            chunk=chunk, scores=score, source=source, context_chunks=context,
            model_scores=details, retrieval_score=combined_score, lexical_score=lexical_score,
        )
        for (chunk, context, source, combined_score, lexical_score), score, details
        in zip(evidence_inputs, scores, component_details)
    ]
    status, best = decide(evidence, thresholds)
    return ClaimVerdict(claim=claim, status=status, best=best, evidence=evidence)


def verify_answer(
    rag_answer,
    index,
    llm,
    nli,
    thresholds: Thresholds = Thresholds(),
    claim_k: int = 3,
    max_evidence: int = 8,
) -> Verification:
    start = time.perf_counter()
    claims = extract_claims(rag_answer.question, rag_answer.answer, llm)
    verdicts = [
        verify_claim(
            claim, index, nli, thresholds,
            answer_hits=rag_answer.hits, claim_k=claim_k, max_evidence=max_evidence,
        )
        for claim in claims
    ]
    faithfulness, contradiction_rate, coverage = summarize(verdicts)
    deberta_rate, textcnn_rate = _combined_support_rates(verdicts, thresholds)
    if deberta_rate is not None and textcnn_rate is not None:
        faithfulness = 0.5 * deberta_rate + 0.5 * textcnn_rate
    return Verification(
        question=rag_answer.question,
        answer=rag_answer.answer,
        verdicts=verdicts,
        faithfulness=faithfulness,
        contradiction_rate=contradiction_rate,
        coverage=coverage,
        latency_s=time.perf_counter() - start,
        deberta_support_rate=deberta_rate,
        textcnn_support_rate=textcnn_rate,
    )
