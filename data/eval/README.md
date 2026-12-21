# Four-mode project evaluation

## Files included

- `questions.csv` is the shared 24-question test set: 16 in-corpus, 5 false-premise, and 3 out-of-corpus questions.
- `claims_to_label.csv` is an older 316-claim experiment file. The `human_ok` column is blank in the supplied copy, so this file is not ground truth.
- `claims_to_label_four_modes.csv` is created by the current evaluator. It contains claim rows from all four modes and is kept separate from the older file.

## Run all four modes

From the project root, after the app dependencies are installed and the TextCNN files have passed their compatibility check, run:

```bash
python -m satyameter.cli eval-run
```

The same question text is sent through each mode:

1. `guarded_rag` — RAG generation followed by DeBERTa verification.
2. `cnn_verification` — the same RAG answer-generation path as Guarded RAG, checked with TextCNN only.
3. `unguarded_baseline` — direct LLM generation with no production claim extraction or verification. Claims are extracted after the answer only to create the manual-review sheet.
4. `guarded_rag_cnn` — RAG generation checked by both models. Its headline score is a fixed 50/50 average of the DeBERTa and TextCNN component support rates. Per-claim labels use the 50/50 average of their NLI probabilities. Old `.env` weight values are ignored.

The output includes the selected verifier, thresholds, answer, extracted claim, verifier decision, evidence fields, individual component scores where available, ensemble weights, and a blank `human_ok` column. The evaluator will not overwrite an existing four-mode file unless `--force` is supplied. It never overwrites the legacy `claims_to_label.csv`.

## Human-label rules

Review each factual claim against an independent reliable source. Do not use the verifier's output as ground truth.

- `1` = the complete factual claim is correct.
- `0` = the claim is materially incorrect or fabricated.
- blank = not reviewed or genuinely undecidable.

Use the same labelling rule for all modes. Report the number of claims and completed labels for each mode. Different modes can produce different numbers of claims, so accuracy percentages should always be shown alongside their denominators. The baseline rows intentionally have no `verifier_status`; do not fill that column with `NOT_FOUND`.

## Calculate results

After saving the independently reviewed labels:

```bash
python -m satyameter.cli eval-score
```

The scorer calculates factual accuracy from `human_ok` labels and reports verifier precision, recall, and F1 only for modes that actually run a verifier. The pure unguarded baseline has no verifier metrics.

`SUPPORTED`, `CONTRADICTED`, and `NOT_FOUND` describe the relationship between a claim and the retrieved evidence. `NOT_FOUND` does not prove that a claim is false. The dashboard's evidence-support score is not factual accuracy and is not used as the human label.

## NLI benchmark note

`models/nli_comparison.json` records a saved standalone MNLI mismatched-validation comparison on 3,000 examples: DeBERTa 90.60% accuracy and TextCNN 46.77% accuracy. These are general NLI benchmark results, not end-to-end Satyameter results. The 50/50 combined mode is an experiment; there is no labelled project-specific result in this ZIP showing that it performs better than DeBERTa alone.

## What is still needed for a stronger evaluation

The current 24-question set is small, and its false-premise and out-of-corpus groups are especially limited. The 316 legacy claims are not labelled. A stronger project evaluation should add more varied questions, label claims independently, reserve a held-out test split, compare DeBERTa, TextCNN, and the weighted ensemble on the same labels, and tune thresholds/weights on a development split only.
