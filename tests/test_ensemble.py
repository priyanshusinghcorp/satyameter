import pytest

from satyameter.verification.ensemble import EnsembleNLI
from satyameter.verification.nli import NLIScores


class FakeComponent:
    def __init__(self, scores):
        self.scores = scores
        self.calls = 0

    def predict(self, pairs):
        self.calls += 1
        return [self.scores for _ in pairs]


def test_ensemble_averages_both_model_scores_and_keeps_components():
    d = FakeComponent(NLIScores(0.93, 0.04, 0.03))
    c = FakeComponent(NLIScores(0.40, 0.20, 0.40))
    ensemble = EnsembleNLI(d, c)
    scores, details = ensemble.predict_with_components([("evidence", "claim")])
    assert scores[0].entailment == pytest.approx(0.665)
    assert scores[0].contradiction == pytest.approx(0.12)
    assert scores[0].neutral == pytest.approx(0.215)
    assert details == [{"DeBERTa": d.scores, "TextCNN": c.scores}]
    assert d.calls == c.calls == 1
    assert "50%/50% NLI probability average" in ensemble.description


def test_ensemble_averages_all_three_nli_scores():
    d = FakeComponent(NLIScores(0.90, 0.05, 0.05))
    c = FakeComponent(NLIScores(0.60, 0.10, 0.30))
    ensemble = EnsembleNLI(d, c)
    scores = ensemble.predict([("evidence", "claim")])
    assert scores[0].entailment == pytest.approx(0.75)
    assert scores[0].contradiction == pytest.approx(0.075)
    assert scores[0].neutral == pytest.approx(0.175)


def test_ensemble_returns_empty_lists_without_pairs():
    d = FakeComponent(NLIScores(0.5, 0.3, 0.2))
    c = FakeComponent(NLIScores(0.4, 0.4, 0.2))
    assert EnsembleNLI(d, c).predict_with_components([]) == ([], [])
    assert d.calls == c.calls == 0


def test_ensemble_normalises_custom_weights():
    d = FakeComponent(NLIScores(1.0, 0.0, 0.0))
    c = FakeComponent(NLIScores(0.0, 1.0, 0.0))
    ensemble = EnsembleNLI(d, c, deberta_weight=9, textcnn_weight=1)
    scores = ensemble.predict([("evidence", "claim")])
    assert ensemble.deberta_weight == pytest.approx(0.9)
    assert ensemble.textcnn_weight == pytest.approx(0.1)
    assert scores[0].entailment == pytest.approx(0.9)
    assert scores[0].contradiction == pytest.approx(0.1)


def test_ensemble_rejects_invalid_weights():
    d = FakeComponent(NLIScores(0.5, 0.3, 0.2))
    c = FakeComponent(NLIScores(0.4, 0.4, 0.2))
    with pytest.raises(ValueError, match="greater than zero"):
        EnsembleNLI(d, c, deberta_weight=0, textcnn_weight=0)
    with pytest.raises(ValueError, match="non-negative"):
        EnsembleNLI(d, c, deberta_weight=-1, textcnn_weight=1)


def test_ensemble_normalises_large_finite_weights_without_overflow():
    d = FakeComponent(NLIScores(1.0, 0.0, 0.0))
    c = FakeComponent(NLIScores(0.0, 1.0, 0.0))
    ensemble = EnsembleNLI(d, c, deberta_weight=1e308, textcnn_weight=1e308)
    assert ensemble.deberta_weight == pytest.approx(0.5)
    assert ensemble.textcnn_weight == pytest.approx(0.5)
