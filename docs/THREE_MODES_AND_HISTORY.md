> This document describes an earlier project version. The current release has four modes and shared 0.55 / 0.90 / 0.20 thresholds. See [FOUR_MODES_AND_HISTORY.md](FOUR_MODES_AND_HISTORY.md) for the current implementation.\n\n# Historical note: earlier three-mode implementation (superseded)

## Mode selection

The Streamlit sidebar provides three mutually exclusive modes:

| Sidebar option | Answer generation | Claim verification |
|---|---|---|
| Guarded RAG | RAG using retrieved evidence | DeBERTa NLI only |
| CNN Verification | Direct LLM answer without RAG context | Claim-level evidence retrieval, then TextCNN only |
| Unguarded Baseline | Direct LLM answer without RAG | No claim verification |

These modes test different system conditions. In **Guarded RAG**, retrieved context is supplied to answer generation and DeBERTa checks the extracted claims. In **CNN Verification**, the answer is first generated without RAG context; only after generation does the system retrieve claim evidence and pass evidence/claim pairs to the standalone TextCNN classifier. DeBERTa is not called. In **Unguarded Baseline**, the LLM generates a direct answer and no retrieval, claim extraction or verifier is run. No score is reported for this baseline because it was not verified.

TextCNN is a CNN architecture trained to classify entailment, neutral and contradiction for an evidence/claim pair. It is a standalone alternative classifier, not an ensemble with DeBERTa. Their probabilities are not averaged, blended or otherwise combined. A missing or incompatible TextCNN checkpoint disables only the CNN Verification option.

## Local history

The SQLite `runs` table stores:

- `mode`: selected experiment mode.
- `model`: generation model identifier, such as `groq:openai/gpt-oss-20b`.
- `verifier_model`: exact verifier identity, such as `DeBERTa NLI (standalone: cross-encoder/nli-deberta-v3-base)`, `TextCNN NLI (standalone)`, or `None — unverified baseline`.
- `faithfulness`, `contradiction_rate` and `coverage`: nullable summary metrics. They remain NULL for the unguarded baseline rather than being written as misleading zeros.

When an existing history database is opened, the application adds the nullable `verifier_model` column if it is missing. Existing records are retained; the interface labels their missing verifier as `Not recorded (older run)`. New history rows show mode, generation model and verification model in separate columns.
