"""Compare TextCNN and DeBERTa independently on the MNLI mismatched validation split.

Run after scripts/train_textcnn.py. These are general MNLI validation metrics,
not a substitute for a separately human-labelled Satyameter-domain test set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from satyameter.config import get_settings  # noqa: E402
from satyameter.verification.nli import NLIModel  # noqa: E402
from satyameter.verification.textcnn import TextCNN  # noqa: E402

LABEL_NAMES = ["entailment", "neutral", "contradiction"]


def labels_from_scores(scores) -> list[int]:
    labels = []
    for score in scores:
        values = [score.entailment, score.neutral, score.contradiction]
        labels.append(max(range(3), key=values.__getitem__))
    return labels


def macro_metrics(gold: list[int], predicted: list[int]) -> dict:
    matrix = [[0, 0, 0] for _ in range(3)]
    for actual, guess in zip(gold, predicted):
        matrix[int(actual)][int(guess)] += 1
    per_class = []
    for index, name in enumerate(LABEL_NAMES):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(3) if row != index)
        fn = sum(matrix[index][col] for col in range(3) if col != index)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"label": name, "precision": precision, "recall": recall, "f1": f1})
    total = len(gold)
    return {
        "examples": total,
        "accuracy": sum(a == p for a, p in zip(gold, predicted)) / total if total else 0.0,
        "macro_precision": sum(x["precision"] for x in per_class) / 3,
        "macro_recall": sum(x["recall"] for x in per_class) / 3,
        "macro_f1": sum(x["f1"] for x in per_class) / 3,
        "per_class": per_class,
        "confusion_matrix_rows_actual_columns_predicted": matrix,
    }



def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-val-samples", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "nli_comparison.json")
    args = parser.parse_args()
    if args.max_val_samples < 1 or args.batch_size < 1:
        raise SystemExit("Validation sample count and batch size must be positive.")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install requirements-cnn-training.txt first.") from exc

    settings = get_settings()
    cnn = TextCNN(
        settings.textcnn_checkpoint, settings.textcnn_vocab,
        cpu_threads=settings.cpu_threads, batch_size=args.batch_size,
    )
    if not cnn.available:
        raise SystemExit("TextCNN checkpoint not found. Train it first with scripts/train_textcnn.py.")

    print("Loading MNLI mismatched validation examples...")
    split = load_dataset("nyu-mll/glue", "mnli")["validation_mismatched"]
    split = split.shuffle(seed=42).select(range(min(args.max_val_samples, len(split))))
    pairs = [(row["premise"], row["hypothesis"]) for row in split]
    gold = [int(row["label"]) for row in split]

    deberta = NLIModel(
        settings.nli_model, max_length=settings.nli_max_length,
        cpu_threads=settings.cpu_threads, batch_size=args.batch_size,
    )
    all_cnn_scores = []
    all_deberta_scores = []
    for start in range(0, len(pairs), args.batch_size):
        batch = pairs[start : start + args.batch_size]
        all_cnn_scores.extend(cnn.predict(batch))
        all_deberta_scores.extend(deberta.predict(batch))
        if start and start % (args.batch_size * 50) == 0:
            print(f"Evaluated {start}/{len(pairs)} examples")

    metrics = {
        "TextCNN (standalone)": macro_metrics(gold, labels_from_scores(all_cnn_scores)),
        "DeBERTa NLI (standalone)": macro_metrics(gold, labels_from_scores(all_deberta_scores)),
    }

    report = {
        "dataset": "GLUE/MNLI validation_mismatched",
        "seed": 42,
        "note": "The models are evaluated independently. No ensemble or probability averaging is used. These are general NLI benchmark results, not a Satyameter-domain human-labelled evaluation.",
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, metric in report["metrics"].items():
        print(
            f"{name}: accuracy={metric['accuracy']:.4f} "
            f"macro_precision={metric['macro_precision']:.4f} "
            f"macro_recall={metric['macro_recall']:.4f} "
            f"macro_f1={metric['macro_f1']:.4f}"
        )
    print(f"Detailed metrics saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
