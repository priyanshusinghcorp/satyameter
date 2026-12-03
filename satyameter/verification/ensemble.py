"""Combine DeBERTa and TextCNN scores with equal weights."""

from __future__ import annotations

from satyameter.verification.nli import NLIScores


class EnsembleNLI:
    def __init__(self, deberta, textcnn):
        self.deberta = deberta
        self.textcnn = textcnn
        self.deberta_weight = 0.5
        self.textcnn_weight = 0.5

    @property
    def description(self) -> str:
        return "DeBERTa + TextCNN NLI ensemble (50/50 weighted probabilities)"

    def predict_with_components(self, pairs: list[tuple[str, str]]):
        if not pairs:
            return [], []

        deberta_scores = self.deberta.predict(pairs)
        textcnn_scores = self.textcnn.predict(pairs)
        if len(deberta_scores) != len(pairs) or len(textcnn_scores) != len(pairs):
            raise RuntimeError("An NLI model returned an unexpected number of scores.")

        combined = []
        details = []
        for d_score, c_score in zip(deberta_scores, textcnn_scores):
            combined.append(
                NLIScores(
                    entailment=(self.deberta_weight * d_score.entailment
                                + self.textcnn_weight * c_score.entailment),
                    contradiction=(self.deberta_weight * d_score.contradiction
                                   + self.textcnn_weight * c_score.contradiction),
                    neutral=(self.deberta_weight * d_score.neutral
                             + self.textcnn_weight * c_score.neutral),
                )
            )
            details.append({"DeBERTa": d_score, "TextCNN": c_score})

        return combined, details

    def predict(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        return self.predict_with_components(pairs)[0]
