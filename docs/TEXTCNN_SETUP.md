# TextCNN verifier and combined-mode setup

Satyameter includes a compatible TextCNN checkpoint and vocabulary. You do not need to retrain the model just to run the current project. Keep `models/textcnn_nli.pt` and `models/textcnn_vocab.json` together.

## Retrain TextCNN (optional)

Install the extra training dependencies after the normal project requirements:

```bash
python -m pip install -r requirements-cnn-training.txt
python scripts/train_textcnn.py --max-train-samples 40000 --max-val-samples 3000 --epochs 4 --max-length 256
```

The training script downloads GLUE/MNLI and writes the checkpoint and vocabulary into `models/`. Back up the current pair before retraining. Record the actual sample counts and training settings if you use the resulting model in an academic report.

## Evaluate the models separately

```bash
python scripts/evaluate_nli_models.py --max-val-samples 3000
```

The evaluation reports accuracy, macro precision, macro recall, macro F1, per-class metrics, and a confusion matrix for DeBERTa and TextCNN separately on the same MNLI mismatched-validation subset. It does not calculate an ensemble and does not evaluate end-to-end Satyameter answers.

## Dashboard behavior

- **Guarded RAG:** RAG generation + DeBERTa NLI only.
- **CNN Verification:** direct LLM generation without RAG context, then claim-level evidence retrieval + TextCNN NLI only.
- **Unguarded baseline:** direct LLM generation only; no production claim extraction, retrieval, or verification.
- **Guarded RAG + CNN:** RAG generation + both NLI models. The headline score is the weighted average of the models' standalone support rates; per-claim statuses use the weighted average of NLI probabilities and the shared thresholds.

The fourth mode starts at 50/50. To change it, add values to `.env`:

```dotenv
ENSEMBLE_DEBERTA_WEIGHT=0.5
ENSEMBLE_TEXTCNN_WEIGHT=0.5
```

The values are normalised by the application. They are experimental controls, not weights tuned from the blank human-review CSV. Do not describe a custom weighting as better unless you evaluate it on labelled development data and confirm it on a separate test set.

The app validates both TextCNN files before enabling the CNN modes. If either file is missing or incompatible, those options remain unavailable and the UI explains why. There is no silent fallback to another verifier.

## Benchmark note

The supplied `models/nli_comparison.json` records a saved standalone comparison on 3,000 MNLI mismatched-validation examples. The snapshot reports 90.60% accuracy for DeBERTa and 46.77% for TextCNN. These figures are general NLI benchmark results, not factual accuracy on the Satyameter corpus.
