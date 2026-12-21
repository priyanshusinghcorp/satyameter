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
    Verification,
    decide,
    rethreshold,
)


def test_four_modes_are_independent_and_have_expected_pipelines():
    assert list(MODE_CONFIGS) == [
        "Guarded RAG", "CNN Verification", "Unguarded baseline", "Guarded RAG + CNN"
    ]
    assert get_mode_config("Guarded RAG").guarded_generation is True
    assert get_mode_config("Guarded RAG").verifier_model == "deberta"
    assert get_mode_config("CNN Verification").guarded_generation is True
    assert get_mode_config("CNN Verification").verifier_model == "textcnn"
    assert get_mode_config("CNN Verification").rewrite_allowed is True
    assert get_mode_config("Unguarded baseline").verify_claims is False
    assert get_mode_config("Unguarded baseline").verifier_model is None
    assert get_mode_config("Guarded RAG + CNN").guarded_generation is True
    assert all(
        get_mode_config(mode).guarded_generation
        for mode in ("Guarded RAG", "CNN Verification", "Guarded RAG + CNN")
    )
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


def _ensemble_evidence(d, c):
    chunk = Chunk("ensemble", "Test", "https://example.org", "Section", 0, "A supporting passage.")
    combined = NLIScores(
        (d.entailment + c.entailment) / 2,
        (d.contradiction + c.contradiction) / 2,
        (d.neutral + c.neutral) / 2,
    )
    return EvidenceScore(
        chunk, combined, "claim", model_scores={"DeBERTa": d, "TextCNN": c}
    )


def test_combined_mode_averages_both_models_before_support_decision():
    thresholds = Thresholds(entail=0.55, contradict=0.90, entail_ceiling=0.20)
    d = NLIScores(0.99, 0.005, 0.005)
    cnn_below = NLIScores(0.20, 0.20, 0.60)
    evidence = _ensemble_evidence(d, cnn_below)
    assert evidence.scores.entailment == 0.595
    assert decide([evidence], thresholds)[0] is Status.SUPPORTED

def test_combined_mode_averages_contradiction_scores():
    thresholds = Thresholds(entail=0.55, contradict=0.90, entail_ceiling=0.20)
    d = NLIScores(0.01, 0.98, 0.01)
    cnn = NLIScores(0.10, 0.95, 0.0)
    evidence = _ensemble_evidence(d, cnn)
    assert decide([evidence], thresholds)[0] is Status.CONTRADICTED

def test_combined_mode_returns_not_found_when_average_is_below_threshold():
    thresholds = Thresholds(entail=0.55, contradict=0.90, entail_ceiling=0.20)
    d = NLIScores(0.50, 0.10, 0.40)
    cnn = NLIScores(0.20, 0.20, 0.60)
    evidence = _ensemble_evidence(d, cnn)
    assert decide([evidence], thresholds)[0] is Status.NOT_FOUND


def test_combined_mode_uses_half_of_deberta_100_and_half_of_cnn_50_for_75():
    from satyameter.verification.verifier import _combined_support_rates

    thresholds = Thresholds(0.55, 0.90, 0.20)
    chunk = Chunk("fifty-fifty", "Test", "https://example.org", "Section", 0, "Evidence.")
    component_pairs = [
        (NLIScores(0.90, 0.05, 0.05), NLIScores(0.90, 0.05, 0.05)),
        (NLIScores(0.90, 0.05, 0.05), NLIScores(0.20, 0.20, 0.60)),
    ]
    verdicts = []
    for number, (d_score, c_score) in enumerate(component_pairs):
        combined = NLIScores(
            (d_score.entailment + c_score.entailment) / 2,
            (d_score.contradiction + c_score.contradiction) / 2,
            (d_score.neutral + c_score.neutral) / 2,
        )
        evidence = EvidenceScore(
            chunk, combined, "claim",
            model_scores={"DeBERTa": d_score, "TextCNN": c_score},
        )
        status, best = decide([evidence], thresholds)
        verdicts.append(ClaimVerdict(f"Claim {number}", status, best, [evidence]))

    deberta_rate, textcnn_rate = _combined_support_rates(verdicts, thresholds)
    assert deberta_rate == 1.0
    assert textcnn_rate == 0.5

    from satyameter.verification.verifier import _weighted_component_support_rate
    combined_score = _weighted_component_support_rate(deberta_rate, textcnn_rate, 0.5, 0.5)
    assert combined_score == pytest.approx(0.75)

    # Exercise the same object and rethresholding path used by the dashboard.
    result = Verification(
        "Question", "Answer", verdicts, combined_score, 0.0, 1.0, 0.1,
        deberta_rate, textcnn_rate, 0.5, 0.5, is_ensemble=True,
    )
    displayed = rethreshold(result, thresholds)
    assert displayed.deberta_support_rate == pytest.approx(1.0)
    assert displayed.textcnn_support_rate == pytest.approx(0.5)
    assert displayed.faithfulness == pytest.approx(0.75)


def test_combined_mode_score_matches_the_labels_from_the_combined_probabilities():
    from satyameter.verification.verifier import _combined_support_rates

    chunk = Chunk("same", "Test", "https://example.org", "Section", 0, "Evidence.")
    verdicts = []
    for i in range(100):
        d = NLIScores(0.90, 0.05, 0.05) if i < 93 else NLIScores(0.20, 0.20, 0.60)
        c = NLIScores(0.90, 0.05, 0.05) if i < 40 else NLIScores(0.20, 0.20, 0.60)
        combined = NLIScores(
            (d.entailment + c.entailment) / 2,
            (d.contradiction + c.contradiction) / 2,
            (d.neutral + c.neutral) / 2,
        )
        evidence = EvidenceScore(
            chunk, combined, "claim", model_scores={"DeBERTa": d, "TextCNN": c}
        )
        status, best = decide([evidence], Thresholds(0.55, 0.90, 0.20))
        verdicts.append(ClaimVerdict(f"Claim {i}", status, best, [evidence]))

    deberta_rate, textcnn_rate = _combined_support_rates(
        verdicts, Thresholds(0.55, 0.90, 0.20)
    )
    assert deberta_rate == 0.93
    assert textcnn_rate == 0.40
    assert 0.5 * deberta_rate + 0.5 * textcnn_rate == 0.665

    from satyameter.verification.verifier import _weighted_component_support_rate
    # This is the example used in the dashboard: 100% DeBERTa and 33% TextCNN.
    assert _weighted_component_support_rate(1.0, 0.33, 0.5, 0.5) == pytest.approx(0.665)
    assert _weighted_component_support_rate(1.0, 1.0 / 3.0, 0.5, 0.5) == pytest.approx(2.0 / 3.0)

    # The dashboard headline is the weighted average of standalone support rates.
    # At 50/50, 93% DeBERTa and 40% TextCNN gives 66.5%.
    result = Verification(
        "Question", "Answer", verdicts, 0.93, 0.0, 1.0, 0.1,
        deberta_rate, textcnn_rate, 0.5, 0.5, is_ensemble=True,
    )
    assert sum(item.status is Status.SUPPORTED for item in verdicts) / len(verdicts) == 0.93
    updated = rethreshold(result, Thresholds(0.55, 0.90, 0.20))
    assert updated.deberta_support_rate == 0.93
    assert updated.textcnn_support_rate == 0.40
    assert updated.faithfulness == pytest.approx(0.665)

    strict = rethreshold(result, Thresholds(0.95, 0.99, 0.10))
    assert strict.deberta_support_rate == 0.0
    assert strict.textcnn_support_rate == 0.0
    assert strict.faithfulness == 0.0
