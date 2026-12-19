from satyameter.ingestion.chunker import Chunk
from satyameter.retrieval.index import Hit
from satyameter.verification.nli import NLIScores, map_labels
from satyameter.verification.verifier import (
    ClaimVerdict,
    EvidenceScore,
    Status,
    Thresholds,
    decide,
    order_evidence_for_display,
    summarize,
    verify_claim,
)

T = Thresholds()


def chunk(i, text="evidence text here"):
    return Chunk(f"c{i}", f"Doc {i}", f"https://x/{i}", "Introduction", i, text)


def ev(i, ent=0.0, con=0.0):
    return EvidenceScore(chunk(i), NLIScores(ent, con, max(0.0, 1 - ent - con)), "claim")


def test_map_labels_reads_order_from_model():
    assert map_labels({0: "contradiction", 1: "entailment", 2: "neutral"}) == {
        "contradiction": 0, "entailment": 1, "neutral": 2,
    }
    assert map_labels({"0": "ENTAILMENT", "1": "NEUTRAL", "2": "CONTRADICTION"})["entailment"] == 0


def test_decide_supported_when_any_chunk_entails():
    status, best = decide([ev(1, ent=0.1, con=0.95), ev(2, ent=0.9)], T)
    assert status is Status.SUPPORTED and best.chunk.chunk_id == "c2"


def test_decide_contradicted_needs_strong_contradiction_and_no_entailment():
    status, best = decide([ev(1, ent=0.05, con=0.97)], T)
    assert status is Status.CONTRADICTED and best.chunk.chunk_id == "c1"


def test_decide_moderate_entailment_blocks_contradiction():
    status, _ = decide([ev(1, ent=0.5, con=0.95)], T)
    assert status is Status.NOT_FOUND


def test_decide_neutral_or_empty_is_not_found():
    assert decide([ev(1, ent=0.1, con=0.1)], T)[0] is Status.NOT_FOUND
    assert decide([], T) == (Status.NOT_FOUND, None)


def verdict(status):
    return ClaimVerdict("c", status, None)


def test_summarize_scores():
    verdicts = [verdict(Status.SUPPORTED)] * 6 + [verdict(Status.CONTRADICTED), verdict(Status.NOT_FOUND)]
    faithfulness, contradiction_rate, coverage = summarize(verdicts)
    assert faithfulness == 0.75 and contradiction_rate == 0.125 and coverage == 0.875


def test_summarize_empty_is_none():
    assert summarize([]) == (None, None, None)


class FakeIndex:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, k=5):
        return [Hit(c, 0.9, r) for r, c in enumerate(self.chunks[:k], start=1)]


class FakeNLI:
    """Entails when the evidence mentions 'penicillin'; contradicts when it mentions 'wrong'."""

    def __init__(self):
        self.pairs = []

    def predict(self, pairs):
        self.pairs.extend(pairs)
        out = []
        for evidence, _ in pairs:
            if "penicillin" in evidence.lower():
                out.append(NLIScores(0.95, 0.02, 0.03))
            elif "wrong" in evidence.lower():
                out.append(NLIScores(0.01, 0.98, 0.01))
            else:
                out.append(NLIScores(0.05, 0.05, 0.9))
        return out


def test_verify_claim_merges_claim_and_answer_evidence_without_duplicates():
    shared = chunk(1, "Penicillin was found by Fleming.")
    index = FakeIndex([shared, chunk(2, "Unrelated text.")])
    answer_hits = [Hit(shared, 0.8, 1), Hit(chunk(3, "More unrelated."), 0.7, 2)]
    nli = FakeNLI()
    v = verify_claim("Fleming found penicillin.", index, nli, answer_hits=answer_hits, claim_k=2)
    ids = [e.chunk.chunk_id for e in v.evidence]
    assert ids == ["c1", "c2", "c3"]  # claim hits first, shared chunk not repeated
    assert v.status is Status.SUPPORTED and len(nli.pairs) == 3


def test_verify_claim_caps_evidence():
    index = FakeIndex([chunk(i) for i in range(10)])
    v = verify_claim("anything", index, FakeNLI(), claim_k=10, max_evidence=4)
    assert len(v.evidence) == 4


def test_verify_claim_contradicted_and_not_found():
    wrong = FakeIndex([chunk(1, "This is wrong information.")])
    assert verify_claim("claim", wrong, FakeNLI()).status is Status.CONTRADICTED
    silent = FakeIndex([chunk(1, "Nothing relevant at all.")])
    assert verify_claim("claim", silent, FakeNLI()).status is Status.NOT_FOUND


def test_is_negated_detects_absence_claims_only():
    from satyameter.verification.verifier import is_negated

    assert is_negated("Albert Einstein never received a Nobel Prize in Chemistry.")
    assert is_negated("Fleming did not discover insulin.")
    assert is_negated("He wasn't born in Japan.")
    assert not is_negated("Albert Einstein was awarded the Nobel Prize in Physics in 1921.")
    assert not is_negated("Notable works include the Nobel lecture.")


class HybridApolloIndex:
    """Dense search misses the return sentence; lexical retrieval can still find it."""

    def __init__(self):
        date_chunk = Chunk(
            "apollo-date", "Apollo 11", "https://example.test/apollo", "Introduction", 0,
            "Apollo 11 took place from July 16–24, 1969, according to the mission chronology.",
        )
        return_chunk = Chunk(
            "apollo-return", "Apollo 11", "https://example.test/apollo", "Introduction", 2,
            "After more than 21 hours on the surface, the crew returned safely to Earth on July 24, "
            "splashing down in the Pacific Ocean.",
        )
        distractor = Chunk(
            "apollo-quarantine", "Apollo 11", "https://example.test/apollo", "Splashdown and quarantine", 94,
            "On August 10, 1969, the Interagency Committee lifted the quarantine on the astronauts.",
        )
        self.chunks = [date_chunk, return_chunk, distractor]

    def search(self, query, k=5):
        # Simulates a dense top result that is about the topic but misses the return date.
        return [Hit(self.chunks[2], 0.78, 1)][:k]


class ApolloContextNLI:
    def predict(self, pairs):
        results = []
        for premise, _claim in pairs:
            has_date = "july 16–24, 1969" in premise.lower()
            has_return = "returned safely to earth on july 24" in premise.lower()
            if has_date and has_return:
                results.append(NLIScores(0.95, 0.02, 0.03))
            else:
                results.append(NLIScores(0.08, 0.08, 0.84))
        return results


def test_hybrid_retrieval_finds_exact_date_fact_missed_by_dense_top_result():
    index = HybridApolloIndex()
    verdict = verify_claim(
        "Apollo 11 returned on July 24 1969.",
        index,
        ApolloContextNLI(),
        thresholds=Thresholds(entail=0.70),
        claim_k=1,
        max_evidence=4,
    )
    assert verdict.status is Status.SUPPORTED
    assert verdict.best is not None
    assert verdict.best.chunk.chunk_id == "apollo-date"
    assert any(c.chunk_id == "apollo-return" for c in verdict.best.context_chunks)
    assert "returned safely to Earth on July 24" in verdict.best.premise


def test_date_parser_accepts_missing_space_between_month_and_day():
    from satyameter.verification.verifier import _claim_date

    assert _claim_date("Apollo 11 returned on July24 1969.") == ("july", "24", "1969")


def test_date_retrieval_requires_month_and_day_to_match_as_a_pair():
    from satyameter.verification.verifier import lexical_relevance

    claim = "Apollo 11 returned on July 24 1969."
    correct_range = Chunk(
        "correct", "Apollo 11", "https://x/correct", "Introduction", 0,
        "Apollo 11 took place from July 16–24, 1969.",
    )
    wrong_day = Chunk(
        "wrong", "Apollo 11", "https://x/wrong", "Introduction", 1,
        "Apollo 11 landed on July 20, 1969; the spacecraft was later returned to Earth.",
    )
    assert lexical_relevance(claim, correct_range) > 0.80
    assert lexical_relevance(claim, wrong_day) < 0.60


def test_bundled_apollo_chunks_keep_return_date_and_adjacent_date_context():
    import json
    from pathlib import Path

    from satyameter.verification.verifier import _adjacent_context, lexical_relevance

    chunks_path = Path(__file__).resolve().parents[1] / "data" / "index" / "chunks.jsonl"
    if not chunks_path.is_file():
        return
    chunks = [Chunk(**json.loads(line)) for line in chunks_path.read_text(encoding="utf-8").splitlines()]
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    claim = "Apollo 11 returned on July 24 1969."

    date_range_chunk = by_id["apollo-11-0000"]
    return_sentence_chunk = by_id["apollo-11-0002"]
    unrelated_date_chunk = by_id["moon-0004"]

    assert lexical_relevance(claim, date_range_chunk) > lexical_relevance(claim, unrelated_date_chunk)

    class CorpusIndex:
        def __init__(self, all_chunks):
            self.chunks = all_chunks

    context = _adjacent_context(CorpusIndex(chunks), date_range_chunk, claim)
    assert return_sentence_chunk in context


def test_bundled_apollo_return_sentence_is_scored_as_its_own_evidence():
    import json
    from pathlib import Path

    chunks_path = Path(__file__).resolve().parents[1] / "data" / "index" / "chunks.jsonl"
    chunks = [Chunk(**json.loads(line)) for line in chunks_path.read_text(encoding="utf-8").splitlines()]
    apollo_chunks = [c for c in chunks if c.doc_title.lower() == "apollo 11"]

    class CorpusIndex:
        def __init__(self, all_chunks):
            self.chunks = all_chunks

        def search(self, query, k=5):
            # Dense ranking returns an adjacent but less precise chunk first.
            return [Hit(next(c for c in self.chunks if c.chunk_id == "apollo-11-0000"), 0.9, 1)]

    class ExactReturnNLI:
        def predict(self, pairs):
            out = []
            for premise, _claim in pairs:
                if "crew returned safely to earth on july 24" in premise.lower():
                    out.append(NLIScores(0.94, 0.02, 0.04))
                else:
                    out.append(NLIScores(0.05, 0.05, 0.90))
            return out

    verdict = verify_claim(
        "Apollo 11 returned on July 24 1969.", CorpusIndex(apollo_chunks), ExactReturnNLI(),
        thresholds=Thresholds(entail=0.70), claim_k=1, max_evidence=8,
    )
    assert verdict.status is Status.SUPPORTED
    assert any(e.chunk.chunk_id == "apollo-11-0002" for e in verdict.evidence)
    assert any("crew returned safely to Earth on July 24" in e.chunk.text for e in verdict.evidence)


def test_evidence_display_puts_verdict_decision_passage_first():
    from satyameter.verification.verifier import ClaimVerdict

    weak = ev(1, ent=0.04, con=0.02)
    strong = ev(2, ent=0.91, con=0.01)
    verdict = ClaimVerdict("claim", Status.SUPPORTED, strong, [weak, strong])
    ordered = order_evidence_for_display(verdict)
    assert ordered[0] is strong
    assert ordered[1] is weak


def test_evidence_display_uses_contradiction_for_contradicted_claims():
    from satyameter.verification.verifier import ClaimVerdict

    weak = ev(1, ent=0.02, con=0.25)
    strong = ev(2, ent=0.01, con=0.96)
    verdict = ClaimVerdict("claim", Status.CONTRADICTED, strong, [weak, strong])
    ordered = order_evidence_for_display(verdict)
    assert ordered[0] is strong


def test_evidence_display_keeps_best_candidate_first_for_not_found():
    from satyameter.verification.verifier import ClaimVerdict

    weak = ev(1, ent=0.12, con=0.10)
    best = ev(2, ent=0.49, con=0.10)
    verdict = ClaimVerdict("claim", Status.NOT_FOUND, best, [weak, best])
    ordered = order_evidence_for_display(verdict)
    assert ordered[0] is best


def test_cached_lexical_index_matches_full_scan_for_claim_candidates():
    from satyameter.verification.verifier import (
        _LexicalCorpusIndex, _get_lexical_index, lexical_relevance,
    )

    chunks = [
        chunk(1, "Apollo 11 took place from July 16–24, 1969."),
        chunk(2, "The crew returned safely to Earth on July 24, splashing down."),
        chunk(3, "The mission landed on the Moon in July 1969."),
        chunk(4, "A completely unrelated article about photosynthesis."),
    ]
    index = FakeIndex(chunks)
    claim = "Apollo 11 returned on July 24 1969."

    cached = _get_lexical_index(index)
    assert cached is _get_lexical_index(index)
    assert isinstance(cached, _LexicalCorpusIndex)

    expected = [
        (lexical_relevance(claim, item), item.chunk_id)
        for item in chunks
        if lexical_relevance(claim, item) > 0
    ]
    expected.sort(key=lambda item: (-item[0], next(i for i, c in enumerate(chunks) if c.chunk_id == item[1])))
    actual = [(score, item.chunk_id) for score, _position, item in cached.search(claim, limit=20)]
    assert actual == expected


def test_lexical_index_keeps_document_and_section_neighbours_together():
    from satyameter.verification.verifier import _LexicalCorpusIndex

    first = Chunk("first", "Apollo 11", "https://x/a", "Timeline", 0, "The mission began in July.")
    second = Chunk("second", "Apollo 11", "https://x/a", "Timeline", 2, "The crew returned on July 24, 1969.")
    other_section = Chunk("other", "Apollo 11", "https://x/a", "Recovery", 1, "Recovery took place in July.")
    corpus = _LexicalCorpusIndex([first, second, other_section])

    assert corpus.nearby(first) == [1]
    assert corpus.nearby(second) == [0]
