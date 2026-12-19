# Changelog

## Repository cleanup and reliability update

- Removed the duplicated nested copy of the project and kept one active application/package tree.
- Added a cached inverted keyword index and document-section lookup for claim evidence retrieval.
- Made the DeBERTa/TextCNN probability weights configurable and recorded them in run history and evaluation output.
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
- Replaced the blue-heavy colours with a softer warm-neutral and sage-green palette.
- Changed the combined headline score to the configured weighted average of DeBERTa and TextCNN standalone support rates.
- Kept the probability blend for per-claim NLI decisions and made that distinction clear in the dashboard.
- Added DeBERTa and TextCNN component support rates and a score-method marker to saved run history, so older records are not presented as if they used the new formula.
