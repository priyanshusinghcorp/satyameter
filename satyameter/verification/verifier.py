"""Claim-level verification: Supported / Contradicted / Not Found, plus answer-level scores."""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum

from satyameter.ingestion.chunker import Chunk
from satyameter.local_text import normalize_text
from satyameter.verification.claims import extract_claims_with_notices
from satyameter.verification.guards import contradiction_problem, support_problem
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
MONTH_NUMBERS = {
    "01": "january", "02": "february", "03": "march", "04": "april",
    "05": "may", "06": "june", "07": "july", "08": "august",
    "09": "september", "10": "october", "11": "november", "12": "december",
}
# Lightweight lexical equivalents help date/event claims retrieve passages whose
# wording differs from the claim (e.g. "returned" vs. "splashdown"). These
# equivalents only affect candidate retrieval; NLI still makes the verdict.
_ALIAS_GROUPS = (
    {"return", "returned", "returning", "splashdown", "splashed", "recovered", "recovery"},
    {"launch", "launched", "launching", "liftoff", "lifted"},
    {"land", "landed", "landing", "touchdown"},
    {"discover", "discovered", "discovering", "discovery"},
    {"invent", "invented", "inventing", "invention"},
    {"build", "built", "building", "construct", "constructed"},
    {"win", "won", "winning", "awarded", "received"},
    {"write", "wrote", "written", "writing", "authored", "composed"},
    {"born", "birth"},
    {"die", "died", "death", "dead"},
    {"found", "founded", "established", "created"},
)
TERM_ALIASES: dict[str, set[str]] = {}
for _group in _ALIAS_GROUPS:
    for _word in _group:
        TERM_ALIASES[_word] = _group


def is_negated(claim: str) -> bool:
    """True if the claim asserts an absence ('never', 'did not'...)."""
    return bool(NEGATION_RE.search(normalize_text(claim)))


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(normalize_text(text))}


def _query_terms(claim: str) -> list[str]:
    """Keep informative words, dates and numbers; discard grammatical glue."""
    terms = []
    seen = set()
    for token in TOKEN_RE.findall(normalize_text(claim).lower()):
        if token in STOPWORDS or (len(token) == 1 and not token.isdigit()) or token in seen:
            continue
        seen.add(token)
        terms.append(token)
    return terms


def _claim_date(claim: str):
    """Extract a month/day/year constraint without treating unrelated dates as matches."""
    text = normalize_text(claim).lower()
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
    # Accept ISO dates like 1969-07-24.
    match = re.search(r"\b(\d{4})-(0[1-9]|1[0-2])-(\d{1,2})\b", text)
    if match:
        return MONTH_NUMBERS[match.group(2)], str(int(match.group(3))), match.group(1)
    return None


def _date_match_score(claim_date, haystack_text: str) -> float:
    """Return 1.0 for the exact date, 0.75 for month/day without the year."""
    month, day, year = claim_date
    normalized = normalize_text(haystack_text).lower()
    patterns = (
        rf"\b{re.escape(month)}\s*(?:(?:\d{{1,2}})\s*-\s*)?{re.escape(day)}(?:st|nd|rd|th)?\b",
        rf"\b{re.escape(day)}(?:st|nd|rd|th)?\s*{re.escape(month)}\b",
    )
    best = 0.0
    for pattern in patterns:
        for match in re.finditer(pattern, normalized):
            if not year:
                return 1.0
            nearby = normalized[match.start():match.end() + 12]
            if re.search(rf"\b{re.escape(year)}\b", nearby):
                return 1.0
            best = max(best, 0.75)
    return best


def _lexical_score(
    terms: list[str], date_constraint, full_text: str, haystack: set[str]
) -> float:
    """Score one passage using cached tokens and the original date rules."""
    if not terms:
        return 0.0

    earned = 0.0
    total = 0.0
    date_terms = set()
    if date_constraint:
        month, day, year = date_constraint
        date_terms.update({month, day})
        if year:
            date_terms.add(year)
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


def lexical_relevance(claim: str, chunk: Chunk) -> float:
    """Weighted query-term coverage with month/day/year matching as one fact."""
    terms = _query_terms(claim)
    full_text = f"{chunk.doc_title} {chunk.section} {chunk.text}"
    return _lexical_score(terms, _claim_date(claim), full_text, _tokens(full_text))


class _LexicalCorpusIndex:
    """A small inverted index for fast keyword and date candidate lookup."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.full_text: list[str] = []
        self.tokens: list[set[str]] = []
        self.text_tokens: list[set[str]] = []
        self.postings: dict[str, list[int]] = defaultdict(list)
        self.by_section: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.position_by_id: dict[str, int] = {}

        for position, chunk in enumerate(chunks):
            full_text = f"{chunk.doc_title} {chunk.section} {chunk.text}"
            tokens = _tokens(full_text)
            self.full_text.append(full_text)
            self.tokens.append(tokens)
            self.text_tokens.append(_tokens(chunk.text))
            self.position_by_id[chunk.chunk_id] = position
            self.by_section[(chunk.doc_title, chunk.section)].append(position)
            for token in tokens:
                self.postings[token].append(position)

    def score(self, claim: str, position: int) -> float:
        return _lexical_score(
            _query_terms(claim), _claim_date(claim),
            self.full_text[position], self.tokens[position],
        )

    def search(self, claim: str, limit: int) -> list[tuple[float, int, Chunk]]:
        terms = _query_terms(claim)
        if not terms:
            return []

        search_terms = set(terms)
        date_constraint = _claim_date(claim)
        if date_constraint:
            search_terms.update(date_constraint)
        for term in tuple(search_terms):
            search_terms.update(TERM_ALIASES.get(term, ()))

        positions: set[int] = set()
        for term in search_terms:
            positions.update(self.postings.get(term, ()))

        ranked = []
        for position in positions:
            score = _lexical_score(
                terms, date_constraint,
                self.full_text[position], self.tokens[position],
            )
            if score > 0:
                ranked.append((score, position, self.chunks[position]))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return ranked[:limit]

    def nearby(self, primary: Chunk, distance: int = 2) -> list[int]:
        position = self.position_by_id.get(primary.chunk_id)
        if position is None:
            return []
        group = self.by_section.get((primary.doc_title, primary.section), ())
        return [
            other for other in group
            if other != position
            and 0 < abs(self.chunks[other].chunk_index - primary.chunk_index) <= distance
        ]


def _get_lexical_index(index) -> _LexicalCorpusIndex | None:
    """Build the lexical index once for each loaded vector index."""
    chunks = getattr(index, "chunks", None)
    if not chunks:
        return None
    cached = getattr(index, "_satyameter_lexical_index", None)
    if cached is None:
        cached = _LexicalCorpusIndex(chunks)
        try:
            setattr(index, "_satyameter_lexical_index", cached)
        except (AttributeError, TypeError):
            # Some test doubles are immutable; they still get the correct,
            # slightly slower fallback below.
            return cached
    return cached


def _candidate_pool(claim: str, index, answer_hits: list | None, claim_k: int):
    """Merge semantic, keyword and answer-context hits before NLI scoring."""
    pool_size = max(20, claim_k * 5)
    records: dict[str, dict] = {}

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

    all_chunks = getattr(index, "chunks", None)
    lexical_index = _get_lexical_index(index) if all_chunks else None
    if lexical_index is not None:
        lexical_hits = lexical_index.search(claim, pool_size)
        for lexical_score, _position, chunk in lexical_hits:
            records.setdefault(
                chunk.chunk_id,
                {"chunk": chunk, "dense_score": None, "source": "lexical"},
            )

    ranked = []
    for record in records.values():
        chunk = record["chunk"]
        if lexical_index is not None:
            position = lexical_index.position_by_id.get(chunk.chunk_id)
            lexical_score = lexical_index.score(claim, position) if position is not None else 0.0
        else:
            lexical_score = lexical_relevance(claim, chunk)

        dense_score = record["dense_score"]
        if dense_score is None:
            # Lexical-only candidates were not in the dense top pool, so use a
            # neutral fallback rather than letting them outrank strong dual matches.
            combined = 0.60 * lexical_score + 0.40 * 0.50
        else:
            # Cosine scores are mapped to [0, 1] before blending with the
            # keyword score. Exact dates and numbers still get useful weight.
            dense_normalized = max(0.0, min(1.0, (dense_score + 1.0) / 2.0))
            combined = 0.60 * lexical_score + 0.40 * dense_normalized
        ranked.append((combined, lexical_score, record["source"], chunk))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def _adjacent_context(index, primary: Chunk, claim: str, max_neighbors: int = 1) -> list[Chunk]:
    """Add a nearby passage from the same section when it helps with context."""
    if max_neighbors <= 0:
        return []

    lexical_index = _get_lexical_index(index)
    if lexical_index is not None:
        positions = lexical_index.nearby(primary)
        neighbors = [
            (lexical_index.score(claim, position), lexical_index.chunks[position])
            for position in positions
        ]
    else:
        all_chunks = getattr(index, "chunks", None)
        if not all_chunks:
            return []
        neighbors = [
            (lexical_relevance(claim, chunk), chunk)
            for chunk in all_chunks
            if chunk.chunk_id != primary.chunk_id
            and chunk.doc_title == primary.doc_title
            and chunk.section == primary.section
            and 0 < abs(chunk.chunk_index - primary.chunk_index) <= 2
        ]

    neighbors.sort(
        key=lambda item: (item[0], -abs(item[1].chunk_index - primary.chunk_index)),
        reverse=True,
    )
    selected = []
    word_count = len(primary.text.split())
    for relevance, neighbor in neighbors:
        if relevance < 0.12:
            continue
        neighbor_words = len(neighbor.text.split())
        if word_count + neighbor_words > 260:
            continue
        selected.append(neighbor)
        word_count += neighbor_words
        if len(selected) >= max_neighbors:
            break
    return sorted(selected, key=lambda chunk: chunk.chunk_index)


def _best_window(part: Chunk, claim: str) -> str:
    """Pick the tightest 1-2 sentence window in a chunk matching the claim.

    MNLI cross-encoders (like DeBERTa-v3-base) were trained on short 1-2 sentence
    premises. On 100-150 word paragraphs, even a near-verbatim match can drop from
    entailment=0.99 to neutral=1.00. Keeping the best sentence (plus the opening
    sentence or previous sentence when needed for coreference) fixes that.
    """
    from satyameter.local_text import split_sentences

    sentences = split_sentences(part.text)
    if len(sentences) <= 1:
        return part.text

    query = set(_query_terms(claim))
    expanded = set(query)
    for term in tuple(query):
        expanded.update(TERM_ALIASES.get(term, ()))
    date_constraint = _claim_date(claim)
    if date_constraint:
        expanded.update(t for t in date_constraint if t)

    title_tokens = _tokens(part.doc_title) - STOPWORDS
    scored = []
    for idx, sentence in enumerate(sentences):
        sent_tokens = _tokens(sentence)
        exact_matches = sent_tokens & query
        # Predicate/fact terms (numbers, verbs, objects) carry more signal than
        # the article's own title, which repeats across the whole page.
        exact_score = sum(
            2.0 if tok.isdigit() else (0.5 if tok in title_tokens else 1.5)
            for tok in exact_matches
        )
        alias_hits = len((sent_tokens & expanded) - query)
        date_bonus = (
            2.5 * _date_match_score(date_constraint, sentence)
            if date_constraint else 0.0
        )
        score = exact_score + alias_hits * 0.8 + date_bonus
        scored.append((score, len(exact_matches), idx))
    scored.sort(key=lambda item: (-item[0], item[2]))
    best_score, _, best_idx = scored[0]

    # If the chunk has no keyword match at all (e.g. a pure paraphrase), keep
    # the first two sentences instead of picking a random sentence.
    if best_score <= 0:
        return " ".join(sentences[:2])

    keep = {best_idx}
    chosen_text = sentences[best_idx]
    has_pronoun_lead = bool(re.match(
        r"^(?:he|she|it|its|they|their|his|her|this|that|these|those)\b",
        chosen_text.strip(),
        re.IGNORECASE,
    ))
    needs_subject = has_pronoun_lead or (
        bool(title_tokens) and not (_tokens(chosen_text) & title_tokens)
    )
    if needs_subject and best_idx != 0:
        # Opening sentence normally introduces the subject (e.g. "Mount Everest...").
        if title_tokens and (_tokens(sentences[0]) & title_tokens):
            keep.add(0)
        else:
            # Neither sentence names the article's subject, so add the title as context.
            return f"{part.doc_title}. {chosen_text}"
    elif len(sentences) > 1 and len(chosen_text.split()) < 16:
        # Very short sentences sometimes split a fact with the neighbor.
        second_idx = scored[1][2]
        if abs(second_idx - best_idx) == 1:
            keep.add(second_idx)
    window = " ".join(sentences[idx] for idx in sorted(keep))
    if title_tokens and not (_tokens(window) & title_tokens):
        return f"{part.doc_title}. {window}"
    return window


def _focus_premise(chunk: Chunk, context_chunks: list[Chunk], claim: str) -> str:
    """Build a short, natural premise for NLI without altering stored chunk text."""
    parts = [_best_window(part, claim) for part in [chunk, *context_chunks]]
    return "\n\n".join(part for part in parts if part)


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
    note: str = ""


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
    ensemble_deberta_weight: float = 0.5
    ensemble_textcnn_weight: float = 0.5
    is_ensemble: bool = False
    notices: tuple[str, ...] = ()


def decide(
    evidence: list[EvidenceScore], t: Thresholds, claim: str | None = None
) -> tuple[Status, EvidenceScore | None]:
    """Use the NLI scores and selected thresholds to label the claim.

    When the claim text is given, a passage can only support it if it passes
    ``support_problem``, and can only contradict it if it passes
    ``contradiction_problem`` (so off-topic chunks cannot trigger false red flags).
    """
    if not evidence:
        return Status.NOT_FOUND, None

    best_entail = max(evidence, key=lambda e: e.scores.entailment)
    support_ok = [
        e for e in evidence
        if not (claim and support_problem(claim, e.premise))
    ]
    supporting = [e for e in support_ok if e.scores.entailment >= t.entail]
    contradicting = [
        e for e in evidence
        if e.scores.contradiction >= t.contradict
        and not (claim and contradiction_problem(claim, e.premise))
    ]
    # A wrong year/number claim (e.g. Nobel Prize year 1945 vs discovery year 1928)
    # can trick NLI into one high entailment while multiple passages contradict it.
    # Otherwise, trust a strong entailment over isolated noisy contradictions.
    if claim and contradicting and supporting:
        has_number = bool(re.search(r"\d{2,}", claim))
        min_contra = 2 if has_number else 3
        best_sup_score = max(e.scores.entailment for e in supporting)
        strong_entail = best_sup_score >= 0.90
        # Only let contradictions override strong entailment when there's a number
        # or overwhelming consensus (at least 3x as many contradicting passages).
        if len(contradicting) >= min_contra and len(contradicting) >= 2 * len(supporting):
            if has_number or not strong_entail or len(contradicting) >= 3 * len(supporting):
                return Status.CONTRADICTED, max(contradicting, key=lambda e: e.scores.contradiction)
    if supporting:
        return Status.SUPPORTED, max(supporting, key=lambda e: e.scores.entailment)

    # A chunk whose entailment was disqualified (e.g. wrong year) should not
    # suppress a legitimate contradiction from another passage.
    best_valid_entail = max(support_ok, key=lambda e: e.scores.entailment) if support_ok else None
    if contradicting and (
        best_valid_entail is None or best_valid_entail.scores.entailment <= t.entail_ceiling
    ):
        return Status.CONTRADICTED, max(contradicting, key=lambda e: e.scores.contradiction)
    return Status.NOT_FOUND, best_entail


def judge(claim: str, evidence: list[EvidenceScore], t: Thresholds) -> ClaimVerdict:
    status, best = decide(evidence, t, claim)
    note = ""
    if status is Status.NOT_FOUND and evidence:
        if best is not None and best.scores.entailment >= t.entail:
            note = support_problem(claim, best.premise)
        if not note:
            best_contra = max(evidence, key=lambda e: e.scores.contradiction)
            if best_contra.scores.contradiction >= t.contradict:
                reason = contradiction_problem(claim, best_contra.premise)
                if reason:
                    note = reason
    return ClaimVerdict(claim=claim, status=status, best=best, evidence=evidence, note=note)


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
        model_verdicts.append(judge(verdict.claim, model_evidence, thresholds))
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


def _weighted_component_support_rate(
    deberta_rate: float | None,
    textcnn_rate: float | None,
    deberta_weight: float,
    textcnn_weight: float,
) -> float | None:
    """Average the two model support rates using the fixed equal weights."""
    if deberta_rate is None or textcnn_rate is None:
        return None
    weights = (float(deberta_weight), float(textcnn_weight))
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Ensemble weights must be finite, non-negative numbers.")
    scale = max(weights)
    if scale <= 0:
        raise ValueError("At least one ensemble weight must be greater than zero.")
    scaled_deberta, scaled_textcnn = weights[0] / scale, weights[1] / scale
    total = scaled_deberta + scaled_textcnn
    return (deberta_rate * scaled_deberta + textcnn_rate * scaled_textcnn) / total



def rethreshold(result: Verification, thresholds: Thresholds) -> Verification:
    """Update the claim labels using the scores already saved in the result."""
    verdicts = []
    for verdict in result.verdicts:
        verdicts.append(judge(verdict.claim, verdict.evidence, thresholds))

    # The combined headline score is the 50/50 average of both component support
    # rates. Per-claim labels still come from the blended NLI probabilities.
    faithfulness, contradiction_rate, coverage = summarize(verdicts)
    deberta_rate, textcnn_rate = _combined_support_rates(verdicts, thresholds)
    if result.is_ensemble:
        if deberta_rate is None and textcnn_rate is None and verdicts:
            # No retrieved evidence means neither component supported a claim.
            deberta_rate, textcnn_rate = 0.0, 0.0
        if deberta_rate is not None and textcnn_rate is not None:
            faithfulness = _weighted_component_support_rate(
                deberta_rate, textcnn_rate,
                result.ensemble_deberta_weight, result.ensemble_textcnn_weight,
            )
        else:
            faithfulness = None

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
    lexical_index = _get_lexical_index(index)
    for combined_score, lexical_score, source, chunk in ranked:
        position = (
            lexical_index.position_by_id.get(chunk.chunk_id)
            if lexical_index is not None else None
        )
        tokens = (
            lexical_index.text_tokens[position]
            if position is not None else _tokens(chunk.text)
        )
        is_duplicate = False
        for prior_chunk, *_ in selected:
            if prior_chunk.doc_title != chunk.doc_title or prior_chunk.section != chunk.section:
                continue
            prior_position = (
                lexical_index.position_by_id.get(prior_chunk.chunk_id)
                if lexical_index is not None else None
            )
            prior_tokens = (
                lexical_index.text_tokens[prior_position]
                if prior_position is not None else _tokens(prior_chunk.text)
            )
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
        # Score this chunk on its own plus one compact neighboring context when
        # useful. Nearby chunks are also scored independently, so a precise fact
        # cannot disappear inside the combined context window.
        context_chunks = _adjacent_context(index, chunk, claim)
        evidence_inputs.append((chunk, context_chunks, source, combined_score, lexical_score))

    pairs = [
        (_focus_premise(chunk, context, claim), claim)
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
    return judge(claim, evidence, thresholds)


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
    claims, notices = extract_claims_with_notices(rag_answer.question, rag_answer.answer, llm)
    verdicts = [
        verify_claim(
            claim, index, nli, thresholds,
            answer_hits=rag_answer.hits, claim_k=claim_k, max_evidence=max_evidence,
        )
        for claim in claims
    ]
    if getattr(nli, "notice", ""):
        notices.append(nli.notice)
    elif getattr(getattr(nli, "deberta", None), "notice", ""):
        notices.append(nli.deberta.notice)
    faithfulness, contradiction_rate, coverage = summarize(verdicts)
    deberta_rate, textcnn_rate = _combined_support_rates(verdicts, thresholds)
    deberta_weight = float(getattr(nli, "deberta_weight", 0.5))
    textcnn_weight = float(getattr(nli, "textcnn_weight", 0.5))
    is_ensemble = hasattr(nli, "deberta_weight") and hasattr(nli, "textcnn_weight")
    if is_ensemble:
        if deberta_rate is None and textcnn_rate is None and verdicts:
            # If no passages were found, each verifier has zero supported claims.
            deberta_rate, textcnn_rate = 0.0, 0.0
        if deberta_rate is not None and textcnn_rate is not None:
            faithfulness = _weighted_component_support_rate(
                deberta_rate, textcnn_rate, deberta_weight, textcnn_weight
            )
        else:
            faithfulness = None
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
        ensemble_deberta_weight=deberta_weight,
        ensemble_textcnn_weight=textcnn_weight,
        is_ensemble=is_ensemble,
        notices=tuple(notices),
    )
