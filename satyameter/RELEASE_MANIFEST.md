# Satyameter release manifest

Release: Four independent experiment modes
Release date: 2026-11-17

## Experiment modes

1. Guarded RAG — RAG generation + DeBERTa NLI only.
2. CNN Verification — direct generation, then claim-evidence retrieval + TextCNN only.
3. Unguarded baseline — direct generation only; no retrieval, claim extraction or verifier at runtime.
4. Guarded RAG + CNN — RAG generation + 90/10 DeBERTa/TextCNN weighted soft voting with shared thresholds.

The dedicated Guarded RAG + CNN mode uses 90% DeBERTa / 10% TextCNN weighted soft voting with the shared decision thresholds; there is no separate component veto. The two standalone verifier modes remain independent: DeBERTa-only Guarded RAG and TextCNN-only CNN Verification. The pure Unguarded baseline performs no verification.

## Packaged assets

- 59 source article JSON files.
- 4,967 indexed chunk metadata records.
- Prebuilt FAISS index and index metadata.
- 24 evaluation questions (16 in-corpus, 5 false-premise, 3 out-of-corpus).
- Standalone MNLI benchmark snapshot supplied from the developer's Windows run.
- Compatible TextCNN checkpoint and vocabulary.
- SQLite run-history and response-cache databases from the uploaded final project.
- Source, documentation, evaluation utilities and tests.

## Local-only files intentionally excluded

- `.env`, `.env.backup`: private API configuration.
- `.venv`, `.git`: machine-specific Python environment and version-control metadata.
- Generated four-mode human-label CSV and evaluation outputs: these are created locally and may contain reviewer labels.

## Verification performed in the release workspace

- Python compileall: passed.
- Pytest: 97 passed, 1 skipped (final threshold/ensemble/timezone update). The skipped test is the FAISS integration test because `faiss-cpu` is not installed in the release-building container.
- CLI and script `--help` smoke checks: passed.
- Four-mode evaluation summary/chart empty-label test: passed; all four modes remain present before any human labels are entered.
- Corpus integrity: 59 valid article JSON files.
- Chunk metadata integrity: 4,967 unique chunk records.
- Evaluation-question integrity: 24 questions with 16/5/3 category split.
- Archive checks: recorded in the release SHA-256 next to the downloadable ZIP.

The target Windows installation should copy its private `.env` into the extracted folder and run `python -m satyameter.cli doctor` after extraction. The archive intentionally excludes `.env` and `.env.backup`. A live Groq request needs the user's configured API key and network access; first-time model loading may download Hugging Face weights.
