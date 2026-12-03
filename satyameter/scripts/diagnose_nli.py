"""Run small real-model NLI sanity probes for Satyameter.

These probes are diagnostics, not a benchmark and not training examples.
They help distinguish an NLI/model problem from retrieval and claim-extraction issues.
Run from the project root with: python scripts/diagnose_nli.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from satyameter.config import get_settings  # noqa: E402
from satyameter.modes import CNN_STARTING_THRESHOLDS, DEBERTA_STARTING_THRESHOLDS  # noqa: E402
from satyameter.verification.ensemble import EnsembleNLI  # noqa: E402
from satyameter.verification.factory import (  # noqa: E402
    build_deberta_verifier, build_textcnn_verifier,
)

CASES = [
    (
        "everest_supported",
        "Mount Everest is the highest mountain on Earth above sea level. Its height was measured in 2020 as 8,848.86 metres.",
        "Mount Everest is the highest mountain on Earth by summit elevation.",
        "entailment",
    ),
    (
        "apollo_return_supported",
        "Apollo 11 took place from July 16–24, 1969. The crew returned safely to Earth on July 24, splashing down in the Pacific Ocean.",
        "Apollo 11 returned safely to Earth on July 24, 1969.",
        "entailment",
    ),
    (
        "height_contradicted",
        "Mount Everest's summit is 8,848.86 metres above sea level.",
        "Mount Everest's summit is 7,000 metres above sea level.",
        "contradiction",
    ),
    (
        "unrelated_neutral",
        "Mount Everest is the highest mountain on Earth above sea level.",
        "The Apollo 11 crew returned to Earth in July 1969.",
        "neutral",
    ),
]


def _label(scores) -> str:
    values = {
        "entailment": scores.entailment,
        "contradiction": scores.contradiction,
        "neutral": scores.neutral,
    }
    return max(values, key=values.get)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run fixed real-model NLI sanity probes (not a benchmark)."
    )
    parser.parse_args()
    settings = get_settings()
    pairs = [(premise, hypothesis) for _name, premise, hypothesis, _expected in CASES]
    print("Satyameter independent real-model NLI diagnostics")
    print("Each model runs separately; scores are never averaged.\n")
    deberta = build_deberta_verifier(settings)
    verifiers = [("DeBERTa NLI (standalone)", deberta)]
    cnn = None
    try:
        cnn = build_textcnn_verifier(settings)
        verifiers.append(("TextCNN NLI (standalone)", cnn))
    except RuntimeError as exc:
        print(f"TextCNN NLI skipped: {exc}\n")

    for model_name, verifier in verifiers:
        print(f"=== {model_name} ===")
        scores = verifier.predict(pairs)
        mismatches = 0
        for (name, _premise, hypothesis, expected), score in zip(CASES, scores):
            predicted = _label(score)
            mismatches += predicted != expected
            print(f"[{name}] expected={expected} predicted={predicted}")
            print(f"  claim: {hypothesis}")
            print(
                f"  scores: E={score.entailment:.3f} "
                f"C={score.contradiction:.3f} N={score.neutral:.3f}\n"
            )
        print(f"{model_name} probe mismatches: {mismatches}/{len(CASES)}\n")
    if cnn is not None:
        ensemble = EnsembleNLI(
            deberta, cnn,
            *settings.normalized_ensemble_weights,
        )
        combined, components = ensemble.predict_with_components(pairs)
        print(f"=== Guarded RAG + CNN ({ensemble.deberta_weight:.0%}/{ensemble.textcnn_weight:.0%}; weighted soft voting) ===")
        for (name, _premise, hypothesis, _expected), score, detail in zip(CASES, combined, components):
            d_score = detail["DeBERTa"]
            c_score = detail["TextCNN"]
            if (d_score.entailment >= DEBERTA_STARTING_THRESHOLDS["entail"]
                    and c_score.entailment >= CNN_STARTING_THRESHOLDS["entail"]):
                verdict = "SUPPORTED"
            elif (d_score.contradiction >= DEBERTA_STARTING_THRESHOLDS["contradict"]
                    and c_score.contradiction >= CNN_STARTING_THRESHOLDS["contradict"]
                    and d_score.entailment <= DEBERTA_STARTING_THRESHOLDS["entail_ceiling"]
                    and c_score.entailment <= CNN_STARTING_THRESHOLDS["entail_ceiling"]):
                verdict = "CONTRADICTED"
            else:
                verdict = "NOT_FOUND"
            print(f"[{name}] decision={verdict}")
            print(
                f"  claim: {hypothesis}\n"
                f"  weighted scores: E={score.entailment:.3f} C={score.contradiction:.3f} N={score.neutral:.3f}\n"
                f"  DeBERTa E={d_score.entailment:.3f}; TextCNN E={c_score.entailment:.3f}\n"
            )
    print("These are diagnostic probes, not benchmark accuracy. Use held-out labels for accuracy claims.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
