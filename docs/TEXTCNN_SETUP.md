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
- **CNN Verification:** the same RAG-generated answer as Guarded RAG, checked with TextCNN NLI only.
- **Unguarded baseline:** direct LLM generation only; no production claim extraction, retrieval, or verification.
- **Guarded RAG + CNN:** RAG generation + both NLI models. The headline score is a fixed 50/50 average of the DeBERTa and TextCNN component support rates; per-claim statuses use the 50/50 average of NLI probabilities and the shared thresholds.

The fourth mode uses a fixed 50/50 split in this release. The headline score is `(DeBERTa support rate × 0.5) + (TextCNN support rate × 0.5)`. A 100% DeBERTa rate and 50% TextCNN rate therefore produce a 75% combined score. Old `ENSEMBLE_*_WEIGHT` settings in `.env` are ignored. The split is an experiment, not a claim that combining models improves accuracy.

The app validates both TextCNN files before enabling the CNN modes. If either file is missing or incompatible, those options remain unavailable and the UI explains why. There is no silent fallback to another verifier.

## Benchmark note

The supplied `models/nli_comparison.json` records a saved standalone comparison on 3,000 MNLI mismatched-validation examples. The snapshot reports 90.60% accuracy for DeBERTa and 46.77% for TextCNN. These figures are general NLI benchmark results, not factual accuracy on the Satyameter corpus.
