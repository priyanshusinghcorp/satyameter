# Project audit and verification notes

This document records the current repository shape and the checks run while preparing the GitHub-ready bundle. It does not claim that every external service or downloaded model was run end to end.

## Repository structure

The active application is kept at the repository root:

- `app/streamlit_app.py` is the Streamlit entry point.
- `satyameter/` contains the Python package imported by the app and CLI.
- `data/` contains the curated Wikipedia articles, prebuilt index, and evaluation files.
- `models/` contains the compatible TextCNN checkpoint and vocabulary.
- `tests/` contains the automated test suite.

The nested duplicate project tree from the uploaded ZIP has been removed. Keeping one copy avoids two different versions of the verifier and documentation being mistaken for the active implementation.

## Current modes

The dashboard has four modes: Guarded RAG (DeBERTa), CNN Verification (TextCNN), Unguarded baseline (no verifier), and Guarded RAG + CNN (50/50 weighted support-rate score, with blended NLI probabilities for individual claim decisions). The weights are configurable. They are not calibrated against human-labelled project claims.

## Checks in this build environment

The build environment has Python, PyTorch, NumPy, and pytest. The tests use fake model clients for most unit-level checks. The TextCNN checkpoint and vocabulary were loaded and a sample prediction was produced. The CLI help command and Python compilation checks also ran.

`faiss-cpu`, `sentence-transformers`, `transformers`, `groq`, and `streamlit` were not installed in the build environment. Because of that, the FAISS integration test was skipped and a full Streamlit/Groq/DeBERTa deployment run could not be performed here. The actual hosted app still needs its Streamlit environment, Internet access for model downloads, and a valid Groq key.

Run the complete suite on a machine with the app requirements installed:

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

## Evaluation status

The bundled question set contains 24 questions (16 in-corpus, 5 false-premise, 3 out-of-corpus). The legacy 316-claim CSV has blank human labels. No end-to-end factual accuracy, verifier precision/recall/F1, or calibrated ensemble benefit is claimed in this release.

The MNLI comparison JSON is a standalone model benchmark snapshot, not a Satyameter-domain evaluation. See [`data/eval/README.md`](../data/eval/README.md) before reporting results.

## Remaining boundaries

- The corpus is limited to 59 English Wikipedia articles and is not updated automatically.
- `NOT_FOUND` is lack of evidence in the current knowledge base, not proof of a false claim.
- The Streamlit run limit is per browser session and is not a complete abuse-prevention system. Use provider-side API usage controls.
- Streamlit Community Cloud local SQLite storage may reset.
- No project-wide software licence has been selected in this bundle. The Wikipedia corpus retains its upstream attribution and share-alike obligations.
