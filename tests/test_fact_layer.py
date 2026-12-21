from satyameter.generation.rag import answer_question
from satyameter.ingestion.chunker import Chunk
from satyameter.layer import check_answer, overall_verdict
from satyameter.local_text import split_claims
from satyameter.pipeline import Satyameter
from satyameter.retrieval.index import Hit
from satyameter.verification.claims import extract_claims_with_notices, parse_claims
from satyameter.verification.fallback import KeywordVerifier, ResilientNLI
from satyameter.verification.guards import support_problem
from satyameter.verification.nli import NLIScores

EVIDENCE = "Alexander Fleming discovered penicillin in 1928 at St Mary's Hospital in London."
CHUNK = Chunk("p-0", "Penicillin", "https://en.wikipedia.org/wiki/Penicillin", "History", 0, EVIDENCE)


class Index:
    chunks = [CHUNK]

    def search(self, query, k=5):
        return [Hit(CHUNK, 0.9, 1)]


class Agreeable:
    """A verifier that wrongly approves everything."""

    description = "agreeable"

    def predict(self, pairs):
        return [NLIScores(0.99, 0.0, 0.01) for _ in pairs]


class Broken:
    description = "broken"
    model_name = "broken"

    def predict(self, pairs):
        raise RuntimeError("cannot download")


class FailingLLM:
    name = "failing"

    def generate(self, *args, **kwargs):
        raise RuntimeError("rate limit")


def test_guards_reject_wrong_year_and_name():
    assert not support_problem("Alexander Fleming discovered penicillin in 1928.", EVIDENCE)
    assert "1945" in support_problem("Alexander Fleming discovered penicillin in 1945.", EVIDENCE)
    assert support_problem("Marie Curie discovered penicillin.", EVIDENCE)
    assert support_problem("Bananas are blue.", EVIDENCE)
    assert not support_problem("The mountain is 8,849 metres.", "The mountain is 8849 metres high.")


def test_claim_splitting_keeps_abbreviations_and_resolves_pronouns():
    claims = split_claims("Dr. A. P. J. Abdul Kalam was a scientist. He was born in 1931.")
    assert len(claims) == 2
    assert "Kalam was born in 1931" in claims[1]


def test_truncated_llm_json_keeps_only_complete_claims():
    assert parse_claims('["Water boils at 100 C.", "Ice melts at') == ["Water boils at 100 C."]


def test_extraction_falls_back_when_the_llm_fails():
    claims, notices = extract_claims_with_notices("q", "Fleming discovered penicillin.", FailingLLM())
    assert claims == ["Fleming discovered penicillin."]
    assert notices


def test_answering_works_without_a_language_model():
    result = answer_question("Who discovered penicillin?", Index(), None)
    assert "Fleming" in result.answer and result.notices


def test_resilient_verifier_falls_back():
    model = ResilientNLI(Broken(), backups=[KeywordVerifier()])
    scores = model.predict([(EVIDENCE, "Alexander Fleming discovered penicillin in 1928.")])
    assert scores[0].entailment > 0.85
    assert model.notice


def test_check_answer_does_not_approve_a_wrong_year():
    pipe = Satyameter(index=Index(), llm=FailingLLM(), nli=Agreeable())
    good = check_answer("Who?", "Alexander Fleming discovered penicillin in 1928.",
                        live_search=False, pipeline=pipe)
    bad = check_answer("Who?", "Alexander Fleming discovered penicillin in 1945.",
                       live_search=False, pipeline=pipe)
    assert good["verdict"] == "SUPPORTED"
    assert bad["verdict"] == "UNVERIFIED"
    assert "1945" in bad["claims"][0]["note"]


def test_overall_verdict_with_no_claims():
    assert overall_verdict(None)[0] == "NOTHING_TO_CHECK"
