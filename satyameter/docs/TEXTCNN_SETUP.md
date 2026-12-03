# TextCNN verifier and combined-mode setup

Satyameter offers DeBERTa-only and TextCNN-only modes, plus a dedicated Guarded RAG + CNN mode that combines DeBERTa (90%) and TextCNN (10%) using shared thresholds on the weighted probability distribution. The pure Unguarded baseline performs no verification.

## Train TextCNN

Run from the project root after the Windows environment is installed:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cnn-training.txt
.\.venv\Scripts\python.exe scripts\train_textcnn.py --max-train-samples 40000 --max-val-samples 3000 --epochs 4 --max-length 256
```

The training script downloads GLUE/MNLI, trains the CNN and writes `models/textcnn_nli.pt` and `models/textcnn_vocab.json`. The TextCNN model is trained for the three NLI classes: entailment, neutral and contradiction. Training settings can be reduced on a constrained laptop, but report the exact sample count and epoch count used.

## Evaluate the models independently

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_nli_models.py --max-val-samples 3000
```

The evaluation reports accuracy, macro precision, macro recall, macro F1, per-class metrics and a confusion matrix for DeBERTa and TextCNN separately on the same MNLI `validation_mismatched` subset. It does not calculate an ensemble or sweep model weights. These are general NLI benchmark results, not a human-labelled Satyameter-domain evaluation.

## Dashboard behavior

- **Guarded RAG:** RAG generation + DeBERTa NLI only.
- **CNN Verification:** direct LLM generation without RAG context, then claim-level evidence retrieval + TextCNN NLI only.
- **Unguarded baseline:** direct LLM generation only; no claim extraction, retrieval or verification.
- **Guarded RAG + CNN:** RAG generation + 90/10 DeBERTa/TextCNN weighted soft voting, using the combined 90/10 probabilities with the shared thresholds.

The dashboard validates the checkpoint and vocabulary before enabling either CNN option. If either file is absent or incompatible, the option remains unavailable and the UI explains why. It does not silently fall back to another model.

## History and reproducibility

Every new run records the generation model and verification model in separate SQLite columns. Existing history rows are migrated automatically; old rows have a blank verifier field and appear as `Not recorded (older run)`.

The 24 project evaluation questions should remain separate from MNLI training. Do not use the older 316-claim CSV as supervised training data while its `human_ok` labels are blank.

## Shared decision thresholds

All verified modes start with the same provisional thresholds:

- Support: 0.55
- Contradiction: 0.90
- Maximum entailment for a contradiction decision: 0.20

These are operating values, not statistically calibrated accuracy guarantees. Validate them against a held-out set of independently human-labelled Satyameter claims. The MNLI benchmark is a general NLI reference and is not end-to-end Satyameter accuracy.

## Combined Guarded RAG + CNN mode

The fourth dashboard mode uses the same compatible TextCNN checkpoint together with DeBERTa at a default 90/10 weighted soft-voting ratio. It is not the standalone CNN mode. The two models' class probabilities are combined (90% DeBERTa, 10% TextCNN), and the shared thresholds are applied to the resulting probability distribution. TextCNN does not have a separate veto. Configure weights with `TEXTCNN_DEBERTA_WEIGHT` and `TEXTCNN_CNN_WEIGHT`. Existing standalone Guarded RAG and CNN Verification modes remain DeBERTa-only and TextCNN-only respectively.
