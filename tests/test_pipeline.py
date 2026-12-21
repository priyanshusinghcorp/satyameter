from satyameter.config import Settings
from satyameter.ingestion.chunker import Chunk
from satyameter.llm.base import LLMClient
from satyameter.pipeline import Satyameter
from satyameter.retrieval.index import Hit
from satyameter.verification.nli import NLIScores
from satyameter.verification.verifier import Status, Thresholds, rethreshold


class FakeIndex:
    def search(self, query, k=5):
        c = Chunk("c1", "Penicillin", "https://x/p", "Discovery", 0, "Fleming discovered penicillin in 1928.")
        return [Hit(c, 0.9, 1)]


class FakeLLM(LLMClient):
    name = "fake:llm"

    def generate(self, system, user, *, temperature=0.0, max_tokens=1024):
        if "search-query editor" in system:
            return "Who discovered penicillin?"
        if "break an answer into atomic" in system:
            return '["Fleming discovered penicillin.", "Penicillin was discovered in 1945."]'
        if "ONLY the numbered passages" in system:
            return "Fleming discovered penicillin in 1928 [1]."
        return "Fleming discovered penicillin in 1945."  # unguarded answer from memory


class FakeNLI:
    description = "Fake DeBERTa NLI (standalone)"

    def __init__(self):
        self.calls = 0

    def predict(self, pairs):
        self.calls += 1
        out = []
        for _, claim in pairs:
            out.append(NLIScores(0.01, 0.98, 0.01) if "1945" in claim else NLIScores(0.97, 0.01, 0.02))
        return out


class FakeCNN(FakeNLI):
    description = "Fake TextCNN NLI (standalone)"
    available = True
    compatibility_message = "compatible"


def make(nli=None, textcnn=None):
    return Satyameter(
        Settings(), index=FakeIndex(), llm=FakeLLM(),
        nli=nli or FakeNLI(), textcnn=textcnn or FakeCNN(),
    )


def test_guarded_pipeline_end_to_end():
    answer, result = make().ask("Who discovered penicillin?", guarded=True)
    assert "[1]" in answer.answer and answer.hits
    statuses = [v.status for v in result.verdicts]
    assert statuses == [Status.SUPPORTED, Status.CONTRADICTED]
    assert result.faithfulness == 0.5 and result.coverage == 1.0


def test_unguarded_pipeline_uses_no_retrieval_but_is_still_verified():
    answer, result = make().ask("Who discovered penicillin?", guarded=False)
    assert answer.hits == [] and "1945" in answer.answer
    assert len(result.verdicts) == 2


def test_rethreshold_changes_status_without_new_model_calls():
    _, result = make().ask("Q?", guarded=True)
    strict = rethreshold(result, Thresholds(entail=0.99, contradict=0.99))
    assert strict.verdicts[0].status is Status.NOT_FOUND  # 0.97 entailment no longer enough
    assert strict.faithfulness == 0.0


def test_textcnn_mode_uses_cnn_only_and_does_not_call_deberta():
    deberta = FakeNLI()
    cnn = FakeCNN()
    answer, result = make(nli=deberta, textcnn=cnn).ask(
        "Who discovered penicillin?", guarded=True, verifier_model="textcnn"
    )
    assert answer.hits
    assert result.verdicts
    assert cnn.calls > 0
    assert deberta.calls == 0


def test_guarded_rag_uses_deberta_only_and_does_not_call_cnn():
    deberta = FakeNLI()
    cnn = FakeCNN()
    _answer, result = make(nli=deberta, textcnn=cnn).ask(
        "Who discovered penicillin?", guarded=True, verifier_model="deberta"
    )
    assert result.verdicts
    assert deberta.calls > 0
    assert cnn.calls == 0


def test_unguarded_baseline_uses_deberta_only():
    deberta = FakeNLI()
    cnn = FakeCNN()
    answer, result = make(nli=deberta, textcnn=cnn).ask(
        "Who discovered penicillin?", guarded=False, verifier_model="deberta"
    )
    assert answer.hits == []
    assert result.verdicts
    assert deberta.calls > 0
    assert cnn.calls == 0


def test_cnn_verification_mode_generates_without_rag_then_uses_textcnn_only():
    deberta = FakeNLI()
    cnn = FakeCNN()
    answer, result = make(nli=deberta, textcnn=cnn).ask(
        "Who discovered penicillin?", guarded=False, verifier_model="textcnn"
    )
    # No question-level passages were given to the generator; verification
    # performs its own claim-specific evidence retrieval afterwards.
    assert answer.hits == []
    assert "1945" in answer.answer
    assert result is not None and result.verdicts
    assert cnn.calls > 0
    assert deberta.calls == 0


def test_unguarded_baseline_skips_claim_extraction_and_verification():
    deberta = FakeNLI()
    cnn = FakeCNN()
    answer, result = make(nli=deberta, textcnn=cnn).ask(
        "Who discovered penicillin?", guarded=False, run_verification=False
    )
    assert answer.hits == []
    assert "1945" in answer.answer
    assert result is None
    assert deberta.calls == 0
    assert cnn.calls == 0


def test_pipeline_uses_thresholds_selected_for_this_run():
    from satyameter.verification.verifier import Thresholds

    pipeline = make()
    _answer, default_result = pipeline.ask("Who discovered penicillin?", guarded=True)
    _answer, strict_result = pipeline.ask(
        "Who discovered penicillin?", guarded=True,
        thresholds=Thresholds(entail=0.99, contradict=0.99, entail_ceiling=0.10),
    )
    assert default_result.faithfulness == 0.5
    assert strict_result.faithfulness == 0.0
    assert strict_result.verdicts[0].status is Status.NOT_FOUND


class ComponentFakeNLI(FakeNLI):
    description = "Fake component NLI"

def test_guarded_rag_cnn_ensemble_calls_both_models_and_keeps_component_scores():
    from satyameter.verification.verifier import Thresholds
    deberta = FakeNLI()
    cnn = FakeCNN()
    pipeline = make(nli=deberta, textcnn=cnn)
    # The pipeline constructs the selected ensemble from its two independent model objects.
    answer = pipeline.answer_rag("Who discovered penicillin?")
    verifier = __import__("satyameter.verification.ensemble", fromlist=["EnsembleNLI"]).EnsembleNLI(
        deberta, cnn
    )
    from satyameter.verification.verifier import verify_answer
    result = verify_answer(answer, pipeline.index, pipeline.llm, verifier, Thresholds(
        .70, .90, .20, cnn_entail=.55, cnn_contradict=.60, cnn_entail_ceiling=.25
    ))
    assert result.verdicts
    assert deberta.calls > 0 and cnn.calls > 0
    for verdict in result.verdicts:
        if verdict.best:
            assert set(verdict.best.model_scores) == {"DeBERTa", "TextCNN"}

def test_pipeline_get_verifier_accepts_ensemble_and_rejects_missing_cnn(tmp_path):
    from satyameter.config import Settings
    from satyameter.pipeline import Satyameter
    class UnavailableCNN:
        available = False
        compatibility_message = "missing"
    pipe = make(nli=FakeNLI(), textcnn=UnavailableCNN())
    import pytest
    with pytest.raises(RuntimeError, match="TextCNN is not available"):
        pipe.get_verifier("ensemble")


def test_guarded_rag_cnn_pipeline_uses_both_models():
    from satyameter.verification.verifier import Thresholds

    deberta = FakeNLI()
    cnn = FakeCNN()
    pipeline = make(nli=deberta, textcnn=cnn)
    answer, result = pipeline.ask(
        "Who discovered penicillin?",
        guarded=True,
        rewrite=True,
        verifier_model="ensemble",
        thresholds=Thresholds(
            0.55, 0.90, 0.20,
            cnn_entail=0.55, cnn_contradict=0.90, cnn_entail_ceiling=0.20,
        ),
    )
    assert answer.hits  # RAG context was used for generation.
    assert result is not None and result.verdicts
    assert deberta.calls > 0 and cnn.calls > 0
    assert all(
        set(v.best.model_scores) == {"DeBERTa", "TextCNN"}
        for v in result.verdicts if v.best is not None
    )


def test_combined_mode_uses_equal_probability_weights_with_shared_thresholds():
    from satyameter.verification.ensemble import EnsembleNLI
    from satyameter.verification.nli import NLIScores
    from satyameter.verification.verifier import Thresholds, decide, EvidenceScore, Status
    from satyameter.ingestion.chunker import Chunk

    class FixedNLI:
        def __init__(self, scores):
            self.scores = scores
        def predict(self, pairs):
            return [self.scores for _ in pairs]

    d = FixedNLI(NLIScores(0.99, 0.005, 0.005))
    c = FixedNLI(NLIScores(0.20, 0.20, 0.60))
    ensemble = EnsembleNLI(d, c)
    scores, components = ensemble.predict_with_components([("evidence", "claim")])
    chunk = Chunk("weighted", "Test", "https://example.org", "Section", 0, "Evidence.")
    evidence = EvidenceScore(chunk, scores[0], "claim", model_scores=components[0])

    # Each model supplies half of the final score.
    assert scores[0].entailment == 0.595
    assert decide([evidence], Thresholds(0.55, 0.90, 0.20))[0] is Status.SUPPORTED



def test_ensemble_headline_is_the_weighted_average_of_component_support_rates():
    class WeakCNN(FakeCNN):
        def predict(self, pairs):
            self.calls += 1
            return [NLIScores(0.20, 0.20, 0.60) for _ in pairs]

    deberta = FakeNLI()
    cnn = WeakCNN()
    pipeline = make(nli=deberta, textcnn=cnn)
    _answer, result = pipeline.ask(
        "Who discovered penicillin?",
        guarded=True,
        rewrite=True,
        verifier_model="ensemble",
        thresholds=Thresholds(0.55, 0.90, 0.20),
    )

    assert result.is_ensemble is True
    assert result.deberta_support_rate == 0.5
    assert result.textcnn_support_rate == 0.0
    assert result.faithfulness == 0.25


def test_pipeline_verifies_an_answer_supplied_by_the_user_without_generating_a_replacement():
    pipeline = make()
    supplied_text = "Alexander Fleming discovered penicillin in 1928."
    answer, result = pipeline.verify_provided_answer(
        "Who discovered penicillin and when?", supplied_text
    )
    assert answer.answer == supplied_text
    assert answer.model == "User-provided answer"
    assert answer.hits
    assert result.question == "Who discovered penicillin and when?"
    assert result.verdicts


def test_pipeline_rejects_questions_over_the_configured_limit():
    import pytest
    from dataclasses import replace

    pipeline = make()
    pipeline.settings = replace(pipeline.settings, max_question_chars=8)
    with pytest.raises(ValueError, match="too long"):
        pipeline.ask("This question is too long", guarded=True)


def test_settings_keep_the_combined_model_weights_fixed_at_fifty_fifty(monkeypatch):
    monkeypatch.setenv("ENSEMBLE_DEBERTA_WEIGHT", "0.9")
    monkeypatch.setenv("ENSEMBLE_TEXTCNN_WEIGHT", "0.1")
    assert Settings().normalized_ensemble_weights == (0.5, 0.5)
