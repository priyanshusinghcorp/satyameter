# Project audit and verification notes

This file records the current repository layout, feature scope and checks performed while preparing the GitHub-ready bundle. It does not claim that every external service or downloaded model has been run end to end.

## Repository structure

The active application is kept at the repository root:

- `app/streamlit_app.py` is the Streamlit entry point.
- `satyameter/` contains the Python package imported by the app and CLI.
- `data/` contains the curated Wikipedia articles, prebuilt index, and evaluation files.
- `models/` contains the TextCNN checkpoint and vocabulary.
- `tests/` contains the automated test suite.

The duplicated nested project tree from the earlier ZIP is not part of the active layout.

## Current features

The dashboard accepts open-ended questions, can generate evidence-grounded RAG answers, and can verify an answer pasted by the user. It supports an optional per-run source-text input, bundled corpus retrieval and live English Wikipedia search. Live search adds up to three relevant articles for a query; it is not a general web search engine.

The four modes are Guarded RAG (RAG answer + DeBERTa), CNN Verification (the same RAG answer-generation path + TextCNN), Unguarded baseline (direct LLM answer without verification), and Guarded RAG + CNN. The two solo verifier modes and the combined mode share the same RAG answer-generation path. The combined support-rate headline is fixed at 50% DeBERTa plus 50% TextCNN for that answer. Per-claim labels use the 50/50 average NLI probabilities. This score is experimental and has not been calibrated against a sufficiently large, independently labelled Satyameter dataset.

## Build checks and runtime limits

The automated test suite and Python compilation checks are run before packaging. The tests use fake model clients for most unit-level checks. A FAISS integration test may be skipped in a build environment without FAISS.

The current packaging environment does not include the complete Streamlit/FAISS/Transformers/Groq runtime, so a full interactive Streamlit run, a live Groq request, a live Wikipedia request and a fresh DeBERTa download cannot be claimed from the packaging tests alone. The deployed app needs the pinned packages in `requirements.txt`, Internet access for model downloads and live Wikipedia requests, and a valid Groq key in Streamlit Secrets.

Run the suite in an installed development environment:

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

## Evaluation status

The bundled question set contains 24 questions (16 in-corpus, 5 false-premise and 3 out-of-corpus). The legacy 316-claim CSV has blank human labels. No end-to-end factual accuracy, verifier precision/recall/F1, or calibrated ensemble benefit is claimed in this release.

The MNLI comparison JSON is a standalone model benchmark snapshot, not a Satyameter-domain evaluation. See [`data/eval/README.md`](../data/eval/README.md) before reporting results.

## Remaining boundaries

- The stored snapshot contains 59 English Wikipedia articles; live mode adds only a small query-specific selection of English Wikipedia pages.
- Optional user source text is temporary for one run and is not independently authenticated.
- `NOT_FOUND` is lack of evidence in the current retrieved material, not proof of a false claim.
- The Streamlit run limit is per browser session and is not a complete abuse-prevention system. Use provider-side API usage controls.
- Streamlit Community Cloud local SQLite storage may reset.
- No project-wide software licence has been selected in this bundle. The Wikipedia corpus retains its upstream attribution and share-alike obligations.
