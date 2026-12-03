# Final project audit notes

## Independent experiment modes

The Streamlit application exposes four distinct modes:

1. Guarded RAG — RAG answer generation, standalone DeBERTa NLI verification.
2. CNN Verification — direct LLM generation without RAG context, followed by claim-level retrieval and standalone TextCNN verification.
3. Unguarded baseline — direct LLM generation only, with no claim extraction or verification.
4. Guarded RAG + CNN — RAG answer generation and 50/50 DeBERTa + TextCNN probability averaging, with shared decision thresholds.

Only the dedicated Guarded RAG + CNN mode calls both models together. Guarded RAG and CNN Verification remain standalone; the unguarded baseline has no score fields because it does not verify claims. CNN-related modes require the compatible trained checkpoint.

## History migration

The `runs` table records the LLM generation model, verifier description, and separate DeBERTa/TextCNN thresholds. The `claims` table records the weighted probabilities and, for the combined mode, each model component score. Existing SQLite history databases are migrated on startup with `ALTER TABLE`; old rows remain intact.

## Tests

Run `python -m pytest -q` from the project root. The tests cover that the DeBERTa mode calls DeBERTa only, the CNN mode calls TextCNN only, and the history database migrates safely. Real-model performance must still be assessed using the local checkpoint and held-out labelled data.


## Four-mode evaluation workflow

The evaluator now runs the same 24 questions through all four modes and writes `data/eval/claims_to_label_four_modes.csv`, preserving the older legacy CSV. Baseline claims are extracted after answer generation only to make a manual-review sheet; no production verification runs in baseline mode. The scoring utility computes factual accuracy from independent `human_ok` labels and verifier PRF only for the modes that actually run a verifier.

All verified modes use shared provisional thresholds: 0.55 support, 0.90 contradiction and 0.20 maximum entailment for a contradiction decision. These are not statistically calibrated final thresholds. Each run's selected thresholds and total runtime are saved in SQLite history. UTC timestamps are converted to Asia/Kolkata for dashboard display; database values remain UTC.
