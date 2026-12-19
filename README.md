# Satyameter

**An evidence-first AI answer checker.**

Satyameter retrieves passages from a small Wikipedia knowledge base, asks an LLM to write an answer from that evidence, breaks the answer into factual claims, and checks those claims with Natural Language Inference (NLI). The dashboard shows the answer, sources, claim-level decisions, and an evidence-support score.

> **Please read this before using the score:** `SUPPORTED` means that the retrieved passage gives evidence for the claim. `CONTRADICTED` means the verifier found strong conflicting evidence. `NOT FOUND` means the knowledge base did not provide enough support. `NOT FOUND` does not mean the claim is false. The score measures evidence support, not absolute truth.

## Quick start

You need **Python 3.12** and a Groq API key. The corpus, FAISS index, and TextCNN model files are already included.

**Windows PowerShell** (recommended for the included setup script):

```powershell
.\setup_windows.ps1
# Add your GROQ_API_KEY to the .env file that the setup creates.
.\run_app.bat
```

The setup script creates a Python 3.12 environment, installs the CPU-only PyTorch build, installs the pinned project dependencies, creates `.env` when needed, and runs the environment checks. Add your Groq key to `.env` before launching the app.

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
# Add GROQ_API_KEY to .env, then:
python -m satyameter.cli doctor
python -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit. The first launch downloads the embedding and DeBERTa model weights, so it needs an Internet connection and some disk space.

The app menu in the upper-right corner keeps Streamlit's **System**, **Light**, and **Dark** theme choices. The light palette uses a warm off-white background with restrained sage-green accents; the dark palette uses charcoal with muted green accents.

## Deploy on Streamlit Community Cloud

1. Extract this ZIP into a new folder. The files inside the ZIP are already arranged as the repository root.
2. Create a GitHub repository and upload the contents of this folder. Keep the `app`, `satyameter`, `data`, `models`, `docs`, and `tests` folders at the top level.
3. In Streamlit Community Cloud, connect the repository, set **Main file path** to `app/streamlit_app.py`, and choose Python 3.12 in Advanced settings if a version needs to be selected.
4. Open the app's **Settings → Secrets** and add your key in TOML format:

   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   ```

5. Deploy. Streamlit installs the packages from `requirements.txt`.
6. If this app was already deployed with an older `requirements.txt`, let Streamlit finish rebuilding after the commit. If the old runtime is still active, open **Manage app** and use **Reboot app** after the new build completes. The current requirements pin a compatible Transformers 4.x version and include `sentencepiece`, which the DeBERTa-v3 tokenizer needs. They also keep NumPy at 1.26.4 and pin PyArrow 25.0.1 plus pandas 2.3.3, avoiding the PyArrow 26 / NumPy 1.x history-view conflict.

Do not upload `.env` or `.streamlit/secrets.toml`, and never put an API key in Python code or GitHub. The included `.gitignore` already excludes these files. The app is public unless you restrict access in Streamlit Cloud. Its ten-runs-per-hour limit is only a light per-browser-session safeguard, not a security boundary or a reliable account-wide quota. Set usage limits in your Groq account as well.

The deployed app uses local SQLite files for response cache and run history. Streamlit Community Cloud storage can be cleared when the app restarts or is redeployed, so do not treat that history as permanent storage.

## What the app does

```mermaid
flowchart TD
    A[Question] --> B[Optional query rewrite]
    B --> C[Sentence Transformer embeddings]
    C --> D[FAISS retrieval]
    D --> E[Evidence-grounded answer generation]
    E --> F[Atomic claim extraction]
    F --> G[Hybrid claim evidence retrieval]
    G --> H[NLI verification]
    H --> I[Claim decisions, passages and summary]
    J[Unguarded baseline] --> K[Direct LLM answer]
```

Claim-level retrieval combines semantic search with a cached inverted keyword index. It gives useful weight to names, dates, and numbers, and can add a nearby passage from the same article section when a fact crosses a chunk boundary. Keyword matching only finds candidate passages; the selected NLI model still makes the final decision.

### Four experiment modes

| Mode | Answer generation | Claim verifier |
|---|---|---|
| **Guarded RAG** | RAG with retrieved passages | DeBERTa only |
| **CNN Verification** | Direct LLM answer, without RAG context | TextCNN only, after claim-level retrieval |
| **Unguarded baseline** | Direct LLM answer | No claim extraction or verification in the production run |
| **Guarded RAG + CNN** | RAG with retrieved passages | 50/50 weighted support-rate score; claim labels use blended NLI probabilities |

The combined mode starts with **50% DeBERTa and 50% TextCNN**. The weights can be changed using `ENSEMBLE_DEBERTA_WEIGHT` and `ENSEMBLE_TEXTCNN_WEIGHT` in `.env`; the application normalises them automatically. This is an experiment, not a proven accuracy improvement. Its headline score is calculated directly from the two standalone support rates: `DeBERTa rate × weight + TextCNN rate × weight`. For example, 100% DeBERTa and 33% TextCNN at 50/50 gives about **66.5%**. The claim-level labels still use the weighted average of each model's NLI probabilities and the shared thresholds, so the dashboard explains both calculations separately.

The shared starting thresholds for verified modes are:

- Support: `0.55`
- Contradiction: `0.90`
- Maximum entailment allowed for a contradiction decision: `0.20`

These are provisional values. They have not been calibrated on a sufficiently large, independently labelled Satyameter dataset.

## Project structure

```text
.
├── app/                  # Streamlit dashboard
├── data/
│   ├── raw/               # 59 retained Wikipedia source articles
│   ├── index/             # Prebuilt FAISS index and chunk metadata
│   └── eval/              # Test questions and human-review CSV files
├── docs/                  # Setup, evaluation and implementation notes
├── models/                # TextCNN checkpoint, vocabulary and benchmark snapshot
├── satyameter/
│   ├── evaluation/        # Four-mode evaluation and scoring
│   ├── generation/        # RAG answer generation
│   ├── ingestion/         # Article loading and chunking
│   ├── llm/               # Groq, Ollama and response cache
│   ├── retrieval/         # Embeddings and FAISS search
│   └── verification/      # Claim extraction and NLI models
├── scripts/               # Model training and diagnostics
├── tests/                 # Automated tests
├── requirements.txt
└── requirements-dev.txt
```

## Evaluation: what has and has not been measured

The bundled `data/eval/questions.csv` has 24 questions: 16 in-corpus, 5 false-premise, and 3 out-of-corpus questions. It is a small project test set, not enough to establish broad accuracy.

`data/eval/claims_to_label.csv` contains 316 claims with blank `human_ok` labels. They are **not ground truth**. The four-mode evaluation creates a separate `claims_to_label_four_modes.csv`, so the original file is left alone:

```bash
python -m satyameter.cli eval-run
```

Review each claim against an independent reliable source. Enter `1` for correct, `0` for materially incorrect, and leave unreviewed or undecidable claims blank. Do not use Satyameter's own verdict as the label. Then calculate the report:

```bash
python -m satyameter.cli eval-score
```

The included `models/nli_comparison.json` is a saved standalone MNLI benchmark snapshot on 3,000 mismatched-validation examples: 90.60% accuracy for DeBERTa and 46.77% for TextCNN. These numbers are **not** end-to-end Satyameter accuracy and do not establish that the ensemble improves either model. A proper comparison needs human-labelled claims, a development/test split, and enough examples in each class.

More detail is in [`data/eval/README.md`](data/eval/README.md).

## Useful commands

```bash
python -m satyameter.cli doctor
python -m satyameter.cli check-llm
python -m satyameter.cli search "Who discovered penicillin?"
python -m satyameter.cli ask "Who discovered penicillin and when?"
python -m satyameter.cli verify "Who discovered penicillin and when?"
python -m satyameter.cli check-claim "Alexander Fleming discovered penicillin in 1928."
python -m satyameter.cli eval-score
pytest -q
```

Only run `fetch` and `build-index` when you intentionally change the corpus or embedding model. The shipped FAISS index must stay paired with its chunk metadata and the embedding model used to build it.

## Optional local LLM

Groq is the default because it avoids running a large text-generation model on a small CPU-only laptop. Ollama is available as an alternative. Install Ollama separately, pull a small model, then set these values in `.env`:

```dotenv
LLM_BACKEND=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:1b
OLLAMA_TIMEOUT_S=180
```

The embedding and NLI models still run locally. The first run needs Internet access to download their weights. The local backend does not need a Groq API key.

## Limits and responsible use

- The bundled knowledge base contains **59 English Wikipedia articles** (4,967 indexed chunks in the supplied snapshot). It is not a search of the whole Internet and does not update itself.
- A true statement may be marked `NOT FOUND` if the retained passages do not state it clearly. A verifier can also make mistakes.
- The TextCNN benchmark is considerably lower than the supplied DeBERTa benchmark. Keep CNN results and the combined mode experimental until a labelled project-specific evaluation supports a different conclusion.
- The claim extractor is LLM-assisted. Review important claims and their source passages instead of treating generated claim lists as complete or authoritative.
- Do not use the system as the only basis for medical, legal, financial, safety, or other high-impact decisions.
- SQLite history and cache are local convenience features, not a durable hosted database.

The source-article list and reuse notes are in [`data/CORPUS_ATTRIBUTION.md`](data/CORPUS_ATTRIBUTION.md). The Wikipedia text retains its upstream licensing and attribution requirements. No blanket software licence is added to this bundle; choose one deliberately before inviting third-party reuse of the code or data.
