# Changelog

## Repository cleanup and reliability update

- Removed the duplicated nested copy of the project and kept one active application/package tree.
- Added a cached inverted keyword index and document-section lookup for claim evidence retrieval.
- Made the DeBERTa/TextCNN probability weights configurable and recorded them in run history and evaluation output.
- Made the combined-mode headline score match the combined claim decisions shown in the dashboard.
- Added input-length checks, safer Wikipedia source links, a light per-session run limit, and clearer `NOT FOUND` wording.
- Replaced console prints in the Groq client with logging and added jitter to its retry delay.
- Updated deployment, evaluation, and model documentation to match the current four-mode implementation.
- Added a separate development requirements file and automated GitHub Actions tests.
