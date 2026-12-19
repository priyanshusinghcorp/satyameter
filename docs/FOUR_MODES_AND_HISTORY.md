# Four Satyameter modes and local run history

## Mode selection

| Mode | Answer generation | Claim verification |
|---|---|---|
| Guarded RAG | RAG with retrieved evidence | DeBERTa NLI only |
| CNN Verification | Direct LLM answer without RAG context | Claim-level evidence retrieval, then TextCNN only |
| Unguarded baseline | Direct LLM answer without RAG | No claim extraction or verifier in the production run |
| Guarded RAG + CNN | RAG with retrieved evidence | Weighted average of the standalone DeBERTa and TextCNN support rates; per-claim labels use blended NLI probabilities |

The combined mode starts with equal 50% weights. Set `ENSEMBLE_DEBERTA_WEIGHT` and `ENSEMBLE_TEXTCNN_WEIGHT` in `.env` to use other non-negative values; the code normalises the pair so the values do not need to add up to one. These are configuration controls, not evidence that any particular weighting is more accurate.

## Shared decision thresholds

All verified modes start with these values:

- Support (entailment): `0.55`
- Contradiction: `0.90`
- Maximum entailment for a contradiction decision: `0.20`

A claim is `SUPPORTED` when its best evidence passage reaches the support threshold. It is `CONTRADICTED` only when the best contradiction score reaches the contradiction threshold and the strongest entailment score remains at or below the entailment ceiling. Otherwise, it is `NOT_FOUND`.

These are provisional operating values, not statistically calibrated accuracy guarantees. They should be evaluated against independently labelled project claims using separate development and held-out test data.

## Evidence handling

- Guarded RAG retrieves passages before answer generation, then checks extracted claims with DeBERTa.
- CNN Verification gives the generator no RAG passages. After generation, the app retrieves evidence for each claim and checks it with TextCNN.
- The unguarded baseline generates directly and does not run production claim extraction, retrieval, or verification.
- Guarded RAG + CNN retrieves passages before generation and checks each claim with both models. The headline score is the configured weighted average of the component support rates; individual labels use the weighted average of the NLI probabilities.

Hybrid claim retrieval uses semantic candidates, question-level answer passages, and a cached inverted keyword index. Date matching keeps month/day/year constraints together. A nearby passage from the same article section can be added as context when it helps. Keyword overlap only chooses passages; the NLI model decides the status.

A compatible TextCNN checkpoint and vocabulary are required for both CNN-related modes. The app validates them before enabling those modes.

## Score interpretation

For Guarded RAG and CNN Verification, the dashboard score is the share of claims marked `SUPPORTED` by the selected verifier. For Guarded RAG + CNN, the headline score is `DeBERTa support rate × DeBERTa weight + TextCNN support rate × TextCNN weight`. With the default 50/50 weights, 100% DeBERTa and 33% TextCNN produce about 66.5%. The per-claim labels still come from the weighted average of both models' NLI probabilities and the same thresholds. The UI shows this distinction so the score and claim labels are not confused. The unguarded baseline has no verification score.

These values measure evidence support from the supplied knowledge base, not factual accuracy. A `NOT_FOUND` result does not prove a claim is false.

## Local history and timezone

SQLite stores timestamps as UTC ISO-8601 values. The dashboard converts them to `Asia/Kolkata` (IST) for display without changing the stored values. The `runs` table stores the selected mode, generation model, verifier description, thresholds, evidence-support metrics, ensemble component support rates, weights and score-method version (when applicable), and elapsed time. The `claims` table stores claim-level outcomes, evidence metadata, and component-model scores where available.

Older local databases are migrated with nullable columns. Existing records are retained. The recent-history screen is rendered as regular Streamlit cards rather than an interactive dataframe, so opening history does not trigger a pandas/PyArrow conversion. On Streamlit Community Cloud, local SQLite data may be cleared on restart or redeployment, so it is not permanent storage.
