"""Train Satyameter's TextCNN NLI verifier on the GLUE/MNLI dataset.

Example (CPU-friendly starting point on an 8 GB laptop):
  python scripts/train_textcnn.py --max-train-samples 40000 --max-val-samples 3000 --epochs 4 --max-length 256

This downloads public MNLI data from Hugging Face. It does not use the
316 Satyameter claim records because those records do not have human labels.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from satyameter.verification.textcnn import (  # noqa: E402
    ENCODING_VERSION,
    HYPOTHESIS_TOKEN,
    PAD_TOKEN,
    PREMISE_TOKEN,
    UNK_TOKEN,
    encode_pair,
    tokenize_pair,
)
from satyameter.verification.textcnn_network import TextCNNNetwork  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Train the TextCNN NLI verifier on MNLI.")
    p.add_argument("--max-train-samples", type=int, default=40000)
    p.add_argument("--max-val-samples", type=int, default=3000)
    p.add_argument("--max-vocab-size", type=int, default=30000)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--embedding-dim", type=int, default=128)
    p.add_argument("--num-filters", type=int, default=96)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=0.002)
    p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=ROOT / "models")
    return p.parse_args()


def build_vocab(rows, max_vocab_size: int) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts.update(tokenize_pair(row["premise"], row["hypothesis"]))
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, PREMISE_TOKEN: 2, HYPOTHESIS_TOKEN: 3}
    for token, _ in counts.most_common(max(0, max_vocab_size - len(vocab))):
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def make_tensors(rows, vocab, max_length, torch):
    ids = [
        encode_pair(row["premise"], row["hypothesis"], vocab, max_length)
        for row in rows
    ]
    labels = [int(row["label"]) for row in rows]
    return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def evaluate(model, loader, criterion, torch, device):
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    with torch.inference_mode():
        for input_ids, labels in loader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            logits = model(input_ids)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * len(labels)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += len(labels)
    return total_loss / max(1, total), correct / max(1, total)


def main() -> int:
    args = parse_args()
    if args.max_train_samples < 100 or args.max_val_samples < 30:
        raise SystemExit("Use at least 100 training and 30 validation examples.")
    if args.epochs < 1 or args.batch_size < 1 or args.max_vocab_size < 4:
        raise SystemExit("Epochs/batch size must be positive and vocabulary size must be at least 4.")
    if args.max_length < 8 or args.embedding_dim < 1 or args.num_filters < 1:
        raise SystemExit("Maximum length must be at least 8; embedding dimension and filters must be positive.")

    try:
        from datasets import load_dataset
        import torch
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise SystemExit(
            "Training dependencies are missing. Install them with: "
            "python -m pip install -r requirements-cnn-training.txt"
        ) from exc

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.cpu_threads))
    device = torch.device("cpu")

    print("Loading GLUE/MNLI from Hugging Face (first run downloads the dataset)...")
    dataset = load_dataset("nyu-mll/glue", "mnli")
    train_split = dataset["train"].filter(lambda row: row["label"] in (0, 1, 2))
    val_split = dataset["validation_matched"].filter(lambda row: row["label"] in (0, 1, 2))
    train_rows = train_split.shuffle(seed=args.seed).select(
        range(min(args.max_train_samples, len(train_split)))
    )
    val_rows = val_split.shuffle(seed=args.seed).select(
        range(min(args.max_val_samples, len(val_split)))
    )
    print(f"Training examples: {len(train_rows):,}; validation examples: {len(val_rows):,}")
    print("MNLI label order: 0=entailment, 1=neutral, 2=contradiction")

    vocab = build_vocab(train_rows, args.max_vocab_size)
    train_x, train_y = make_tensors(train_rows, vocab, args.max_length, torch)
    val_x, val_y = make_tensors(val_rows, vocab, args.max_length, torch)
    train_loader = DataLoader(
        TensorDataset(train_x, train_y), batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(val_x, val_y), batch_size=args.batch_size, shuffle=False
    )

    model = TextCNNNetwork(
        vocab_size=len(vocab),
        embedding_dim=args.embedding_dim,
        num_filters=args.num_filters,
        kernel_sizes=(2, 3, 4, 5),
        num_classes=3,
        dropout=0.35,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = torch.nn.CrossEntropyLoss()

    best_accuracy = -1.0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "textcnn_nli.pt"
    vocab_path = args.output_dir / "textcnn_vocab.json"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for step, (input_ids, labels) in enumerate(train_loader, start=1):
            input_ids, labels = input_ids.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(labels)
            seen += len(labels)
            if step % 50 == 0:
                print(f"Epoch {epoch}/{args.epochs} | step {step}/{len(train_loader)}")

        val_loss, val_accuracy = evaluate(model, val_loader, criterion, torch, device)
        print(
            f"Epoch {epoch}: train_loss={running_loss / max(1, seen):.4f} "
            f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}"
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "max_length": args.max_length,
                        "embedding_dim": args.embedding_dim,
                        "num_filters": args.num_filters,
                        "kernel_sizes": [2, 3, 4, 5],
                        "dropout": 0.35,
                        "label_order": ["entailment", "neutral", "contradiction"],
                        "encoding_version": ENCODING_VERSION,
                        "dataset": "GLUE/MNLI",
                        "train_examples": len(train_rows),
                        "validation_examples": len(val_rows),
                        "validation_accuracy": best_accuracy,
                        "seed": args.seed,
                    },
                },
                checkpoint_path,
            )
            vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    print(f"\nBest validation accuracy: {best_accuracy:.4f}")
    print(f"Saved TextCNN checkpoint: {checkpoint_path}")
    print(f"Saved vocabulary: {vocab_path}")
    print("Restart Streamlit after training so the combined verifier is loaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
