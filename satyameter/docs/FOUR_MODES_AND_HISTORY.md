# Four Satyameter modes and local run history

## Mode selection

| Sidebar option | Answer generation | Claim verification |
|---|---|---|
| Guarded RAG | RAG using retrieved evidence | DeBERTa NLI only |
| CNN Verification | Direct LLM generation without RAG context | Claim-level evidence retrieval, then TextCNN only |
| Unguarded baseline | Direct LLM generation without RAG | No claim extraction or verification |
| Guarded RAG + CNN | RAG using retrieved evidence | 90% DeBERTa + 10% TextCNN weighted soft voting |

The four modes remain independent. Only Guarded RAG + CNN runs both NLI models together. The combined mode forms one probability distribution by weighting DeBERTa at 90% and TextCNN at 10%, then applies the same decision thresholds used by the standalone modes. TextCNN does not have a separate veto or strict-consensus requirement.

## Shared decision thresholds

All verified modes start with the same operating thresholds:

- Support (entailment): 0.55
- Contradiction: 0.90
- Maximum entailment for a contradiction decision: 0.20

A claim is SUPPORTED when the best evidence passage reaches the support threshold. It is CONTRADICTED only when the best contradiction score reaches the contradiction threshold and the strongest entailment score remains at or below the entailment ceiling. Otherwise, it is NOT FOUND.

These are provisional operating values, not statistically calibrated accuracy guarantees. They should be evaluated against a held-out set of independently human-labelled Satyameter claims. The general MNLI benchmark and a small number of sample questions are not substitutes for that validation.

## Evidence handling

- Guarded RAG retrieves passages before answer generation and verifies claims with DeBERTa.
- CNN Verification does not provide question-level RAG context to the generator. It retrieves evidence for claims after generation and verifies with TextCNN.
- Unguarded baseline performs direct generation only; it does not retrieve, extract claims or verify.
- Guarded RAG + CNN retrieves evidence before generation, then verifies each claim with the 90/10 weighted DeBERTa/TextCNN probabilities.

A compatible TextCNN checkpoint is required for both CNN-related modes. If missing or incompatible, those modes remain visible but execution is disabled with a specific explanation.

## Local history and timezone

SQLite stores timestamps as timezone-aware UTC ISO-8601 values. The dashboard converts those values to `Asia/Kolkata` (India Standard Time, UTC+05:30) for display and labels them `IST`. The stored UTC values are not rewritten. Existing run rows and claim records are retained.

The `runs` table stores the selected mode, generation model, verifier description, thresholds, evidence-grounded scores and elapsed time. The `claims` table stores claim-level outcomes, evidence metadata and, for the combined mode, both component-model probabilities.

## Score interpretation

The dashboard Faithfulness Score is Supported claims divided by all extracted claims. It is an evidence-grounded support rate for one run, not factual accuracy. For the Unguarded baseline it is blank because verification is not run. The four-mode accuracy experiment must be calculated separately from human labels against independent sources.
