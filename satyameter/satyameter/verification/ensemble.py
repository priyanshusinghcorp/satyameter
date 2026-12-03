"""DeBERTa + TextCNN 90/10 NLI ensemble for the dedicated RAG + CNN mode.

The final probability distribution is a weighted soft vote. Shared decision
thresholds are applied to that combined distribution; neither component has
a separate veto/consensus gate.
"""

from __future__ import annotations

from satyameter.verification.nli import NLIScores


class EnsembleNLI:
    def __init__(self, deberta, textcnn, deberta_weight: float = 0.90, textcnn_weight: float = 0.10):
        if deberta_weight < 0 or textcnn_weight < 0 or (deberta_weight + textcnn_weight) <= 0:
            raise ValueError("Ensemble weights must be non-negative and have a positive sum.")
        total = float(deberta_weight + textcnn_weight)
        self.deberta_weight = float(deberta_weight) / total
        self.textcnn_weight = float(textcnn_weight) / total
        self.deberta = deberta
        self.textcnn = textcnn

    @property
    def description(self) -> str:
        return (
            f"DeBERTa + TextCNN NLI ensemble "
            f"({self.deberta_weight:.0%}/{self.textcnn_weight:.0%} weighted soft voting)"
        )

    def predict_with_components(self, pairs: list[tuple[str, str]]):
        if not pairs:
            return [], []
        deberta_scores = self.deberta.predict(pairs)
        textcnn_scores = self.textcnn.predict(pairs)
        if len(deberta_scores) != len(pairs) or len(textcnn_scores) != len(pairs):
            raise RuntimeError("An NLI component returned an unexpected number of predictions.")

        combined = []
        details = []
        for d_score, c_score in zip(deberta_scores, textcnn_scores):
            wd, wc = self.deberta_weight, self.textcnn_weight
            combined.append(NLIScores(
                entailment=wd * d_score.entailment + wc * c_score.entailment,
                contradiction=wd * d_score.contradiction + wc * c_score.contradiction,
                neutral=wd * d_score.neutral + wc * c_score.neutral,
            ))
            details.append({"DeBERTa": d_score, "TextCNN": c_score})
        return combined, details

    def predict(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        return self.predict_with_components(pairs)[0]
