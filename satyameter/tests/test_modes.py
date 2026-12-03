from types import SimpleNamespace

import pytest

from satyameter.modes import (
    CNN_STARTING_THRESHOLDS,
    DEBERTA_STARTING_THRESHOLDS,
    MODE_CONFIGS,
    get_mode_config,
)
from satyameter.ingestion.chunker import Chunk
from satyameter.verification.nli import NLIScores
from satyameter.verification.verifier import (
    ClaimVerdict,
    EvidenceScore,
    Status,
    Thresholds,
    decide,
)


def test_four_modes_are_independent_and_have_expected_pipelines():
    assert list(MODE_CONFIGS) == [
        "Guarded RAG", "CNN Verification", "Unguarded baseline", "Guarded RAG + CNN"
    ]
    assert get_mode_config("Guarded RAG").guarded_generation is True
    assert get_mode_config("Guarded RAG").verifier_model == "deberta"
    assert get_mode_config("CNN Verification").guarded_generation is False
    assert get_mode_config("CNN Verification").verifier_model == "textcnn"
    assert get_mode_config("Unguarded baseline").verify_claims is False
    assert get_mode_config("Unguarded baseline").verifier_model is None
    assert get_mode_config("Guarded RAG + CNN").guarded_generation is True
    assert get_mode_config("Guarded RAG + CNN").verifier_model == "ensemble"


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="Unknown Satyameter mode"):
        get_mode_config("RAG + magic")


def test_all_verifier_modes_share_the_same_starting_thresholds():
    from satyameter.modes import SHARED_THRESHOLDS

    expected = {"entail": 0.55, "contradict": 0.90, "entail_ceiling": 0.20}
    assert SHARED_THRESHOLDS == expected
    assert CNN_STARTING_THRESHOLDS == expected
    assert DEBERTA_STARTING_THRESHOLDS == expected


def test_shared_support_threshold_is_applied_to_standalone_models():
    supported = _evidence(NLIScores(entailment=0.551, contradiction=0.10, neutral=0.349))
    thresholds = Thresholds(entail=0.55, contradict=0.90, entail_ceiling=0.20)
    assert decide([supported], thresholds)[0] is Status.SUPPORTED



def _evidence(scores):
    chunk = Chunk("c1", "Test", "https://example.org", "Section", 0, "Evidence text.")
    return EvidenceScore(chunk=chunk, scores=scores, source="claim")


from satyameter.verification.nli import NLIScores
from satyameter.verification.verifier import EvidenceScore

def _ensemble_evidence(d, c, weighted=None):
    chunk = Chunk("ensemble", "Test", "https://example.org", "Section", 0, "A supporting passage.")
    combined = weighted or NLIScores(
        0.9 * d.entailment + 0.1 * c.entailment,
        0.9 * d.contradiction + 0.1 * c.contradiction,
        0.9 * d.neutral + 0.1 * c.neutral,
    )
    return EvidenceScore(chunk, combined, "claim", model_scores={"DeBERTa": d, "TextCNN": c})

def test_combined_mode_uses_weighted_soft_vote_without_component_veto():
    thresholds = Thresholds(entail=0.55, contradict=0.90, entail_ceiling=0.20)
    d = NLIScores(0.99, 0.005, 0.005)
    # TextCNN is below the support threshold, but its 10% weight must not veto
    # a strong DeBERTa result in the 90/10 combined distribution.
    cnn_below = NLIScores(0.20, 0.20, 0.60)
    evidence = _ensemble_evidence(d, cnn_below)
    assert evidence.scores.entailment >= 0.55
    assert decide([evidence], thresholds)[0] is Status.SUPPORTED


def test_combined_mode_applies_shared_contradiction_threshold_to_weighted_vote():
    thresholds = Thresholds(entail=0.55, contradict=0.90, entail_ceiling=0.20)
    d = NLIScores(0.01, 0.98, 0.01)
    cnn = NLIScores(0.10, 0.95, 0.0)
    evidence = _ensemble_evidence(d, cnn)
    assert decide([evidence], thresholds)[0] is Status.CONTRADICTED


def test_combined_mode_returns_not_found_when_weighted_scores_miss_thresholds():
    thresholds = Thresholds(entail=0.55, contradict=0.90, entail_ceiling=0.20)
    d = NLIScores(0.50, 0.10, 0.40)
    cnn = NLIScores(0.20, 0.20, 0.60)
    evidence = _ensemble_evidence(d, cnn)
    assert decide([evidence], thresholds)[0] is Status.NOT_FOUND
