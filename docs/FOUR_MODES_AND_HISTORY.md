# Four Satyameter modes and local run history

## Mode selection

| Sidebar option | Answer generation | Claim verification |
|---|---|---|
| Guarded RAG | RAG using retrieved evidence | DeBERTa NLI only |
| CNN Verification | Direct LLM generation without RAG context | Claim-level evidence retrieval, then TextCNN only |
| Unguarded baseline | Direct LLM generation without RAG | No claim extraction or verification |
| Guarded RAG + CNN | RAG using retrieved evidence | 50% DeBERTa + 50% TextCNN probability averaging |

The four modes remain independent. Only Guarded RAG + CNN runs both NLI models together. For each evidence and claim pair, the three DeBERTa probabilities and the three TextCNN probabilities are averaged with equal weights. For example, 93% entailment from DeBERTa and 40% from TextCNN produce 66.5% combined entailment. The usual decision thresholds are then applied to the averaged scores.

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
- Guarded RAG + CNN retrieves evidence before generation, then verifies each claim with the 50/50 average of DeBERTa and TextCNN probabilities.

A compatible TextCNN checkpoint is required for both CNN-related modes. If missing or incompatible, those modes remain visible but execution is disabled with a specific explanation.

## Local history and timezone

SQLite stores timestamps as timezone-aware UTC ISO-8601 values. The dashboard converts those values to `Asia/Kolkata` (India Standard Time, UTC+05:30) for display and labels them `IST`. The stored UTC values are not rewritten. Existing run rows and claim records are retained.

The `runs` table stores the selected mode, generation model, verifier description, thresholds, evidence-grounded scores and elapsed time. The `claims` table stores claim-level outcomes, evidence metadata and, for the combined mode, both component-model probabilities.

## Score interpretation

For Guarded RAG and CNN Verification, the dashboard score is the share of claims marked SUPPORTED by that model. For Guarded RAG + CNN, it is the average of the DeBERTa and TextCNN support rates, with each model contributing 50%. The Unguarded baseline has no score because verification is not run. These scores measure support from retrieved evidence, not factual accuracy. The four-mode accuracy experiment must be calculated separately from human labels against independent sources.
