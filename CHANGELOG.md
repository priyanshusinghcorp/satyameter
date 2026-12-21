# Changelog

## Fact-check layer and deployment fixes (December 2026)

- Fixed live Wikipedia search, which requested an unsupported extract length for several pages at once.
- Fixed Streamlit Cloud install: CPU-only PyTorch instead of the multi-gigabyte GPU build.
- Added number, date and name checks so a verifier cannot approve a wrong year on its own.
- Added fallbacks for a missing Groq key, a failed language model and a failed NLI model.
- Fixed truncated claim lists, unclosed SQLite connections and run history shared between visitors.
- Added `satyameter.layer.check_answer`, an overall verdict and DEPLOY.md.

## Repository cleanup and reliability update

- Removed the duplicated nested copy of the project and kept one active application/package tree.
- Added a cached inverted keyword index and document-section lookup for claim evidence retrieval.
- Recorded DeBERTa/TextCNN component scores and their score method in run history and evaluation output.
- Added input-length checks, safer Wikipedia source links, a light per-session run limit, and clearer `NOT FOUND` wording.
- Replaced console prints in the Groq client with logging and added jitter to its retry delay.
- Updated deployment, evaluation, and model documentation to match the current four-mode implementation.
- Added a separate development requirements file and automated GitHub Actions tests.


## Deployment hotfix — December 2026

- Restored the Streamlit System, Light and Dark theme choices by defining separate light and dark theme variants.
- Kept the app menu available with Streamlit's automatic toolbar mode.
- Pinned the NLI runtime to a compatible dependency set and added the DeBERTa-v3 tokenizer dependency.
- Load DeBERTa-v3's DeBERTa-v2 sequence-classification class directly, with clearer errors for dependency, download and architecture failures.


## History, colour and combined-score fix — December 2026

- Pinned PyArrow 25.0.1 and pandas 2.3.3 to keep them compatible with the project's NumPy 1.26.4 setup.
- Reworked recent run history to use normal Streamlit cards instead of a dataframe, so the history view does not depend on PyArrow conversion.
- Replaced the blue-heavy colours with a neutral graphite/ivory palette and restrained copper accents. The earlier sage-green variation is no longer used.
- Changed the combined headline score to a fixed 50/50 average of the RAG/DeBERTa and TextCNN component support rates.
- Kept the probability blend for per-claim NLI decisions and made that distinction clear in the dashboard.
- Added DeBERTa and TextCNN component support rates and a score-method marker to saved run history, so older records are not presented as if they used the new formula.


## Open-ended question and answer checking

- Added query-specific live Wikipedia retrieval alongside the saved 59-article corpus. The live extracts are embedded for the current run only and are not written into the saved FAISS index.
- Added a separate workflow for pasting an existing answer and checking its factual claims.
- Added optional user-provided source text, chunked and embedded for one run only.
- Fixed the combined headline to use a fixed 50% DeBERTa + 50% TextCNN support-rate calculation. A 100% component and 50% component produce a 75% headline.
- Reworked the dashboard into a graphite/ivory interface with restrained copper accents and repositioned the trust/verification label as a compact header badge.
- Clarified source limitations: the app accepts open-ended inputs, but its evidence sources are the bundled corpus plus live English Wikipedia results.


## Comparable verifier modes

- Changed CNN Verification to use the same RAG-generated answer and evidence retrieval path as Guarded RAG. It now checks that answer with TextCNN only.
- This makes the solo DeBERTa and solo TextCNN support rates comparable with the two component rates used by Guarded RAG + CNN, so the requested 50/50 formula is consistent.
