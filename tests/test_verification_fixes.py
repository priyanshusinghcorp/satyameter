import numpy as np

from satyameter.ingestion.chunker import Chunk
from satyameter.local_text import extractive_answer, normalize_text
from satyameter.retrieval.augmented import AugmentedSearchIndex
from satyameter.retrieval.index import Hit
from satyameter.storage import SQLiteStore
from satyameter.verification.claims import extract_claims_with_notices, parse_claims
from satyameter.verification.guards import contradiction_problem, support_problem
from satyameter.verification.nli import NLIScores
from satyameter.verification.verifier import (
    ClaimVerdict,
    EvidenceScore,
    Status,
    Thresholds,
    _candidate_pool,
    _claim_date,
    _date_match_score,
    _focus_premise,
    decide,
    judge,
)


def test_normalize_text_cleans_unicode_spaces_and_dashes():
    assert normalize_text("Apollo\u202f11 non\u2011violence July\u00a016\u201324, \u201cEagle\u201d") == (
        'Apollo 11 non-violence July 16-24, "Eagle"'
    )


def test_guards_handle_decimals_indian_commas_signs_and_demonyms():
    assert not support_problem("Water boils at 100.0 degrees.", "Water boils at 100 degrees Celsius.")
    assert not support_problem("The population is 1,00,000 people.", "The city has 100000 people.")
    assert not support_problem("Chinese scientists tested it.", "China has a space program and scientists.")
    assert "-273.15" in support_problem(
        "Temperature can drop to -273.15 degrees.", "Absolute zero is 273.15 degrees."
    )
    assert not support_problem(
        "Ashoka promoted non\u2011violence after the war.",
        "Ashoka promoted non-violence after the Kalinga war.",
    )
    assert not support_problem(
        "Apollo\u202f11 returned on July\u202f24, 1969.",
        "Apollo 11 returned safely to Earth on July 24, 1969.",
    )


def test_contradiction_guard_blocks_off_topic_chunks_but_allows_real_conflicts():
    # Off-topic passage from the real eval CSV issue: should NOT confirm contradiction.
    assert contradiction_problem(
        "Splitting water releases oxygen.",
        "The process does not involve carbon dioxide fixation directly.",
    )
    assert contradiction_problem(
        "Neil Armstrong descended in the Lunar Module Eagle.",
        "Armstrong was born in rural Washington Township, Ohio, on August 5, 1930.",
    )
    # Real conflicts share the subject/topic and must still be allowed.
    assert not contradiction_problem(
        "Alexander Fleming discovered penicillin in 1945.",
        "Alexander Fleming discovered penicillin in 1928.",
    )
    assert not contradiction_problem(
        "Mount Everest's summit is 7,000 metres above sea level.",
        "Mount Everest's summit is 8,848.86 metres above sea level.",
    )
    assert not contradiction_problem(
        "Marie Curie discovered penicillin.",
        "Alexander Fleming discovered penicillin in 1928.",
    )


def test_disqualified_entailment_does_not_block_real_contradiction():
    wrong_year_ev = EvidenceScore(
        Chunk("c1", "Doc", "https://x/1", "Intro", 0, "Alexander Fleming discovered penicillin."),
        NLIScores(0.95, 0.01, 0.04),
        "claim",
    )
    real_conflict_ev = EvidenceScore(
        Chunk("c2", "Doc", "https://x/2", "Intro", 1, "Alexander Fleming discovered penicillin in 1928."),
        NLIScores(0.02, 0.96, 0.02),
        "claim",
    )
    status, best = decide(
        [wrong_year_ev, real_conflict_ev],
        Thresholds(),
        claim="Alexander Fleming discovered penicillin in 1945.",
    )
    assert status is Status.CONTRADICTED
    assert best is real_conflict_ev


def test_judge_records_note_when_off_topic_contradiction_is_withheld():
    off_topic = EvidenceScore(
        Chunk("c1", "Photosynthesis", "https://x/1", "Overview", 0, "Carbon dioxide fixation differs here."),
        NLIScores(0.0, 0.99, 0.01),
        "claim",
    )
    verdict = judge("Splitting water releases oxygen.", [off_topic], Thresholds())
    assert verdict.status is Status.NOT_FOUND
    assert "subject" in verdict.note


def test_date_matching_checks_all_occurrences_and_iso_dates():
    assert _claim_date("Apollo 11 returned on 1969-07-24.") == ("july", "24", "1969")
    text = "First tested July 24, 1968. Crew returned July 24, 1969."
    assert _date_match_score(("july", "24", "1969"), text) == 1.0


def test_hybrid_pool_does_not_let_lexical_only_beat_strong_dual_match():
    both = Chunk("both", "Penicillin", "https://x/1", "Discovery", 0,
                 "Alexander Fleming discovered penicillin in 1928 at St Mary's.")
    lex_only = Chunk("lex", "Penicillin", "https://x/2", "Other", 1,
                     "Alexander Fleming discovered penicillin in 1928.")

    class DualIndex:
        chunks = [both, lex_only]

        def search(self, query, k=5):
            return [Hit(both, 0.85, 1)]

    ranked = _candidate_pool(
        "Alexander Fleming discovered penicillin in 1928.", DualIndex(), None, claim_k=2
    )
    assert ranked[0][3].chunk_id == "both"
    assert ranked[0][0] > ranked[1][0]


def test_augmented_index_keeps_deeper_bundled_chunks_on_partial_live_fetch():
    bundled_intro = Chunk(
        "apollo-0", "Apollo 11", "https://en.wikipedia.org/wiki/Apollo_11", "Introduction", 0,
        "Apollo 11 was the American spaceflight that first landed humans on the Moon in July 1969.",
    )
    bundled_deep = Chunk(
        "apollo-94", "Apollo 11", "https://en.wikipedia.org/wiki/Apollo_11", "Quarantine", 94,
        "On August 10, 1969, the Interagency Committee lifted the quarantine on the astronauts.",
    )
    live_intro = Chunk(
        "live-apollo-0", "Apollo 11", "https://en.wikipedia.org/wiki/Apollo_11", "Introduction", 0,
        "Apollo 11 was the American spaceflight that first landed humans on the Moon in July 1969.",
    )

    class BaseIndex:
        chunks = [bundled_intro, bundled_deep]

        @staticmethod
        def _embed(texts):
            out = []
            for t in texts:
                low = t.lower()
                out.append([1.0, 0.0] if "quarantine" in low else [0.0, 1.0])
            return np.asarray(out, dtype="float32")

        def search(self, query, k=5):
            return [Hit(bundled_deep, 0.92, 1), Hit(bundled_intro, 0.50, 2)][:k]

    aug = AugmentedSearchIndex(BaseIndex(), [live_intro])
    ids = {c.chunk_id for c in aug.chunks}
    assert "live-apollo-0" in ids
    assert "apollo-0" not in ids  # replaced by overlapping live intro
    assert "apollo-94" in ids  # deeper bundled chunk preserved!
    hits = aug.search("When was Apollo 11 quarantine lifted?", k=3)
    assert hits[0].chunk.chunk_id == "apollo-94"


def test_focus_premise_trims_long_chunk_and_adds_subject_only_when_missing():
    filler = [f"Unrelated background detail number {i} fills this long Wikipedia paragraph with noise." for i in range(12)]
    opening = "Mount Everest is Earth's highest mountain above sea level."
    named_target = "Mount Everest's summit elevation is 8,848.86 metres above sea level."
    pronoun_target = "Its summit elevation is 8,848.86 metres above sea level."

    chunk_named = Chunk("e1", "Mount Everest", "https://x/e", "Height", 0, " ".join([opening, *filler, named_target]))
    focused_named = _focus_premise(chunk_named, [], "What is Mount Everest's elevation in metres?")
    assert named_target in focused_named
    assert len(focused_named.split()) < len(chunk_named.text.split())

    chunk_pronoun = Chunk("e2", "Mount Everest", "https://x/e", "Height", 0, " ".join([opening, *filler, pronoun_target]))
    focused_pronoun = _focus_premise(chunk_pronoun, [], "What is Mount Everest's elevation in metres?")
    assert opening in focused_pronoun
    assert pronoun_target in focused_pronoun

    unnamed_opening = "As a humanist and writer, he denounced colonial rule across the region."
    anthem_target = 'His compositions were chosen as national anthems: India\'s "Jana Gana Mana".'
    chunk_title = Chunk("t1", "Rabindranath Tagore", "https://x/t", "Songs", 0, " ".join([unnamed_opening, *filler, anthem_target]))
    focused_title = _focus_premise(chunk_title, [], "Rabindranath Tagore wrote Jana Gana Mana.")
    assert focused_title.startswith("Rabindranath Tagore.")
    assert anthem_target in focused_title


def test_contradiction_guard_requires_at_least_one_key_name():
    reason = contradiction_problem(
        "Ashoka promoted non-violence.",
        "The independence struggle followed a policy of non-violence and civil disobedience.",
    )
    assert "Ashoka" in reason


def test_decide_lets_consensus_contradiction_catch_wrong_year_but_protects_non_numeric_entailment():
    # Wrong year trap: 1 ambiguous Nobel mention of 1945 vs 2 discovery passages saying 1928.
    ambiguous = EvidenceScore(
        Chunk("c1", "Alexander Fleming", "https://x/1", "Intro", 0,
              "Alexander Fleming won the 1945 Nobel Prize for the discovery of penicillin."),
        NLIScores(0.96, 0.01, 0.03),
        "claim",
    )
    contra1 = EvidenceScore(
        Chunk("c2", "Penicillin", "https://x/2", "Discovery", 0,
              "Alexander Fleming discovered penicillin in 1928."),
        NLIScores(0.01, 0.99, 0.0),
        "claim",
    )
    contra2 = EvidenceScore(
        Chunk("c3", "Penicillin", "https://x/3", "History", 1,
              "Penicillin was discovered by Fleming in 1928, not later."),
        NLIScores(0.01, 0.98, 0.01),
        "claim",
    )
    status, _ = decide(
        [ambiguous, contra1, contra2],
        Thresholds(),
        claim="Alexander Fleming discovered penicillin in 1945.",
    )
    assert status is Status.CONTRADICTED

    # Non-numeric claim with strong entailment (0.99) vs 2 noisy legend/context contradictions.
    strong = EvidenceScore(
        Chunk("a1", "India", "https://x/a1", "Ancient", 0,
              "Ashoka adopted Buddhism and promoted non-violence."),
        NLIScores(0.99, 0.0, 0.01),
        "claim",
    )
    noise1 = EvidenceScore(
        Chunk("a2", "Ashoka", "https://x/a2", "Legend", 1,
              "A legend claims Ashoka resorted to violence after conversion."),
        NLIScores(0.0, 0.99, 0.01),
        "claim",
    )
    noise2 = EvidenceScore(
        Chunk("a3", "Ashoka", "https://x/a3", "Legend", 2,
              "Ashoka issued an order for violence according to the legend."),
        NLIScores(0.0, 0.99, 0.01),
        "claim",
    )
    status2, _ = decide([strong, noise1, noise2], Thresholds(), claim="Ashoka promoted non-violence.")
    assert status2 is Status.SUPPORTED


def test_extractive_answer_deduplicates_overlapping_sentences():
    text = "Alexander Fleming discovered penicillin in 1928 at St Mary's Hospital in London."
    hits = [
        Hit(Chunk("c1", "Penicillin", "https://x/1", "A", 0, text), 0.9, 1),
        Hit(Chunk("c2", "Penicillin", "https://x/1", "B", 1, text), 0.8, 2),
    ]
    ans = extractive_answer("Who discovered penicillin?", hits, max_sentences=3)
    assert ans.count("Alexander Fleming discovered penicillin") == 1


def test_fenced_empty_json_does_not_trigger_sentence_fallback():
    class EmptyClaimsLLM:
        name = "fake:empty"

        def generate(self, *args, **kwargs):
            return "```json\n[]\n```"

    claims, notices = extract_claims_with_notices("Hi?", "Hello there friend.", EmptyClaimsLLM())
    assert claims == []
    assert notices == []
    assert parse_claims("```json\n[]\n```") == []


def test_storage_persists_verdict_note(tmp_path):
    from types import SimpleNamespace

    store = SQLiteStore(tmp_path / "history.sqlite")
    chunk = Chunk("c1", "Penicillin", "https://x/p", "History", 0, "Discovered in 1928.")
    ev = SimpleNamespace(chunk=chunk, scores=NLIScores(0.95, 0.01, 0.04))
    verdict = ClaimVerdict(
        "Discovered in 1945.", Status.NOT_FOUND, ev, [ev],
        note="The number or date 1945 is not in the evidence.",
    )
    answer = SimpleNamespace(question="When?", rewritten_query=None, answer="In 1945.", model="fake")
    verification = SimpleNamespace(
        verdicts=[verdict], faithfulness=0.0, contradiction_rate=0.0, coverage=0.0, latency_s=0.1
    )
    run_id = store.save_run(answer, verification, "Guarded RAG", verifier_model="DeBERTa")
    claims = store.claims_for_run(run_id)
    assert claims[0]["note"] == "The number or date 1945 is not in the evidence."
