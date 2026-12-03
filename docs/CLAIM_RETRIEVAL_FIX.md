# Claim-level evidence retrieval fix

## Root cause found in the Apollo 11 run

The bundled Apollo 11 knowledge-base chunks already contained the required information:

- `apollo-11-0000` contains the mission date range, **July 16–24, 1969**.
- `apollo-11-0002` says that the crew **returned safely to Earth on July 24, splashing down in the Pacific Ocean**.
- `apollo-11-0088` provides the detailed recovery sequence and records the July 24 splashdown.

The previous claim verifier searched only a small semantic top-k for each claim, then appended the answer's question-level passages and stopped at the evidence limit. Broad Apollo 11 passages could therefore crowd out the exact date-bearing introduction chunk. The knowledge-base article itself was not missing the fact.

## Changes made

1. **Hybrid claim retrieval:** candidate passages now come from an oversampled semantic search, the answer's retrieved passages, and a corpus-wide lexical scan.
2. **Date-aware matching:** month/day/year are treated as a grouped date constraint. For example, `July 20, 1969` plus `December 24, 1968` does not count as evidence for `July 24, 1969`.
3. **Event wording equivalents:** claim retrieval can connect wording such as `returned` with `splashdown` or `recovered`. These equivalents only select candidates; they do not determine the final verdict.
4. **Adjacent context:** when useful, one nearby chunk from the same article section is supplied together to NLI. Distinct nearby chunks are also scored independently; the earlier index-distance filter could suppress a neighbouring but non-overlapping fact. Context windows are capped to reduce silent tokenizer truncation.
5. **Transparent display and history:** the dashboard and CLI display adjacent context, and run history stores the context used for the decision.
6. **The selected verifier remains the decision-maker:** lexical matching cannot mark a claim SUPPORTED or CONTRADICTED. The dashboard selects DeBERTa-only, TextCNN-only, or the dedicated 50/50 DeBERTa/TextCNN probability average per run. Lexical matching cannot itself decide a claim status.

## Operational notes

- The existing FAISS index does not need to be rebuilt; the fix uses the existing `chunks.jsonl` metadata for lexical matching and adjacent context.
- TextCNN does not need to be retrained for this retrieval fix. Keep the existing local checkpoint and vocabulary files.
- DeBERTa retains its 0.70 support threshold. Standalone TextCNN has a separate provisional 0.55 support threshold because its confidence scale differs; this starting point was informed by the supplied diagnostic probes and is not statistically calibrated. Keep the earlier 86.7% dashboard Faithfulness Score separate from factual accuracy.
- DeBERTa and TextCNN are standalone alternatives. `scripts/evaluate_nli_models.py` reports their independent results on the same MNLI mismatched sample.

## Regression coverage

Tests cover hybrid retrieval recovering a date-bearing fact missed by the dense top result, correct month/day pairing, and the bundled Apollo 11 adjacent-chunk relationship. Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Follow-up NLI input correction

The initial TextCNN encoder placed all premise tokens before the hypothesis and hard-truncated the combined sequence. Long passages could therefore remove the hypothesis, which is essential for NLI. The encoder now reserves a token budget for the hypothesis, the network excludes padding-only convolution windows during max-pooling, and checkpoints carry an `encoding_version`. Legacy checkpoints are rejected safely and the runtime falls back to DeBERTa until a compatible TextCNN checkpoint is trained.


## Threshold policy superseded by final release

The earlier model-specific 0.70/0.55 support recommendation is superseded by the final shared-threshold configuration: 0.55 support, 0.90 contradiction and 0.20 maximum entailment for contradiction decisions across all verified modes. The combined mode uses 50/50 probability averaging.


The earlier 70/30 weighted-soft-voting description is historical and superseded. Guarded RAG + CNN now averages the DeBERTa and TextCNN probabilities at 50/50. The overall combined support score is also the average of the two models’ supported-claim rates.
