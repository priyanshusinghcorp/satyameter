# Changelog

## Four independent experiment modes
- Added a standalone **CNN Verification** mode: direct LLM answer generation without RAG context, then claim-level evidence retrieval and TextCNN-only verification.
- Kept **Guarded RAG** as RAG generation + DeBERTa-only verification.
- Kept **Unguarded baseline** as direct LLM generation with no retrieval, claim extraction or verification.
- Replaced Guarded RAG + CNN with the restored 90/10 DeBERTa/TextCNN soft-voting verifier and strict same-passage consensus.
- Updated history to distinguish generation model and verifier; baseline runs store NULL verification fields instead of fabricated zero scores.
- Added regression tests for CNN-only non-RAG generation, RAG + CNN, and a true unguarded baseline.


## Reliability pass — 2026-11-16

- Added canonical definitions and tests for all four independent experiment modes.
- Added separate provisional TextCNN and DeBERTa decision thresholds so CNN confidence is not judged using DeBERTa's default threshold scale.
- Passed the selected thresholds through the pipeline and persisted them per run.
- Added total runtime persistence and history columns for both thresholds.
- Added a live sidebar warning for the most recently saved standalone MNLI TextCNN benchmark, when available.
- Kept Guarded RAG and CNN Verification as separate standalone model conditions; the dedicated RAG + CNN mode performs the explicit 90/10 combination described below.


## Restored combined RAG + CNN mode
- Restored the dedicated Guarded RAG + CNN option as a 90% DeBERTa / 10% TextCNN weighted soft-voting verifier.
- Added a strict same-passage consensus gate requiring both models to meet separate thresholds; disagreements remain NOT_FOUND.
- Preserved standalone DeBERTa-only Guarded RAG, TextCNN-only CNN Verification and the pure Unguarded baseline.
- Added separate combined-mode threshold controls and persistence to local history/evaluation exports.


## Final threshold, ensemble and history consistency update

- Unified all verified modes at 0.55 support, 0.90 contradiction and 0.20 maximum entailment for contradiction decisions.
- Changed Guarded RAG + CNN from weighted probabilities plus strict component consensus to actual 90/10 weighted soft-vote decisions.
- Kept the four independent generation/verification modes unchanged.
- Kept UTC timestamps in SQLite and converted history display to India Standard Time (`Asia/Kolkata`, UTC+05:30).
- Added regression tests for weighted voting, shared thresholds and IST conversion.
