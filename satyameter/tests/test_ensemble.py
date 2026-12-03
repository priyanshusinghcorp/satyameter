from satyameter.verification.ensemble import EnsembleNLI
from satyameter.verification.nli import NLIScores


class FakeComponent:
    def __init__(self, scores):
        self.scores = scores
        self.calls = 0

    def predict(self, pairs):
        self.calls += 1
        return [self.scores for _ in pairs]


def test_ensemble_applies_90_10_weighted_soft_voting_and_retains_components():
    d = FakeComponent(NLIScores(0.90, 0.05, 0.05))
    c = FakeComponent(NLIScores(0.40, 0.20, 0.40))
    ensemble = EnsembleNLI(d, c, 0.90, 0.10)
    scores, details = ensemble.predict_with_components([("evidence", "claim")])
    assert abs(scores[0].entailment - 0.85) < 1e-9
    assert abs(scores[0].contradiction - 0.065) < 1e-9
    assert abs(scores[0].neutral - 0.085) < 1e-9
    assert details == [{"DeBERTa": d.scores, "TextCNN": c.scores}]
    assert d.calls == c.calls == 1
    assert "90%/10%" in ensemble.description


def test_ensemble_normalizes_weights_and_rejects_invalid_weights():
    import pytest

    d = FakeComponent(NLIScores(1 / 3, 1 / 3, 1 / 3))
    c = FakeComponent(NLIScores(1 / 3, 1 / 3, 1 / 3))
    normalized = EnsembleNLI(d, c, 9, 1)
    assert normalized.deberta_weight == 0.9
    assert normalized.textcnn_weight == 0.1
    with pytest.raises(ValueError, match="positive sum"):
        EnsembleNLI(d, c, 0, 0)
