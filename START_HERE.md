# Satyameter — first run and teacher demonstration

## Before starting

### Updating an existing Windows installation (recommended for the current Satyameter user)

1. Stop Streamlit with `Ctrl+C` in its terminal.
2. Make a backup copy of `.env`, `data\history.sqlite`, `data\cache.sqlite`, and any local evaluation labels you want to preserve.
3. Extract the release ZIP into a new folder first, or carefully overlay it onto the existing project folder. If Windows asks which version to keep, remember that the archive contains the release copy of the source, database and model files.
4. The release ZIP intentionally omits `.env`, `.env.backup`, `.venv` and `.git`. Keep your private `.env` separately and copy it into the extracted project folder yourself. The archive includes the current SQLite history, cache and compatible TextCNN model files from the uploaded release.

Do not delete the existing project folder before extracting this update. If you install into a new folder, copy your private `.env` into it. The compatible TextCNN checkpoint and vocabulary are included in this release.

### Fresh installation

- Extract the ZIP into a normal folder such as `C:\dev\satyameter`.
- Use 64-bit Python 3.12.
- Keep an Internet connection available for package/model downloads and Groq requests.
- Add your own `GROQ_API_KEY` to `.env` (never share that file).

## First-time setup (Windows 11)

Open PowerShell in the extracted `satyameter` folder and run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup_windows.ps1
```

If the setup script creates a new `.env`, open it and set your Groq API key. If you already have a valid `.env` from your previous project folder, copy that file into this folder instead. Do not upload or share it.

Check the environment:

```powershell
.\.venv\Scripts\python.exe -m satyameter.cli doctor
.\.venv\Scripts\python.exe -m satyameter.cli check-llm
```

Start the dashboard:

```powershell
.\run_app.bat
```

The first dashboard run downloads the embedding and NLI model weights. The prebuilt FAISS index and curated article corpus are already included, so do not run `fetch` or `build-index` for the first demonstration.


## Choose between the four independent experiment modes

The left sidebar exposes four separate options:

- **Guarded RAG** — query rewriting, evidence retrieval and RAG answer generation, followed by DeBERTa NLI verification only.
- **CNN Verification** — direct LLM answer generation without RAG context; claims are then extracted, evidence is retrieved for each claim, and TextCNN alone verifies them.
- **Unguarded baseline** — direct LLM answer only. No RAG retrieval, claim extraction or verification is performed; no faithfulness score is shown.
- **Guarded RAG + CNN** — RAG answer generation followed by the 50/50 average of DeBERTa and TextCNN probabilities. For example, 93% and 40% entailment scores combine to 66.5%.

The run-history table records the selected mode, generation model, verifier, shared thresholds and timestamp displayed in India Standard Time (IST). The baseline displays `None (baseline; not run)` as its verification model. Legacy rows without saved verifier metadata remain marked `Not recorded (older run)`.

### Train TextCNN once to enable both CNN modes

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cnn-training.txt
.\.venv\Scripts\python.exe scripts\train_textcnn.py --max-train-samples 40000 --max-val-samples 3000 --epochs 4 --max-length 256
.\.venv\Scripts\python.exe scripts\evaluate_nli_models.py --max-val-samples 3000
.\.venv\Scripts\python.exe -m satyameter.cli doctor
```

Training downloads MNLI and requires Internet access. A compatible checkpoint and vocabulary are required for CNN Verification and Guarded RAG + CNN. If they are missing or incompatible, both modes remain visible but cannot be run; the app does not silently substitute DeBERTa.

## Suggested 3-minute demonstration

1. **In-scope question:** `Who discovered penicillin and when?` Show the rewritten query, generated answer, source passages and claim-by-claim labels.
2. **Another in-scope question:** `Who created the Python programming language?` Open the retrieved source and show how the claim maps to evidence.
3. **Out-of-scope / unsupported question:** `What is the capital of Atlantis?` Explain that a `NOT_FOUND` result means the configured knowledge base did not provide support; it is not itself proof that the claim is false.
4. Change the support threshold in the sidebar to demonstrate that the current NLI scores can be reclassified without calling the models again.
5. Open **Recent local run history** to show the experiment mode, generation model and verification model separately, together with the score and claim count.

## What to explain to the teacher

- Satyameter is a middleware prototype: it rewrites the retrieval query, retrieves source passages, generates an answer, extracts atomic claims and checks each claim using Natural Language Inference.
- Supported, Contradicted and Not Found are evidence-relationship labels.
- For the standalone modes, the score is the share of claims marked SUPPORTED. In Guarded RAG + CNN, it is the 50/50 average of the DeBERTa and TextCNN support rates. It measures support from retrieved evidence, not absolute truth.
- The system uses a curated 59-article corpus (4,967 indexed chunks in the supplied index). Its coverage is intentionally bounded.
- Groq is the recommended LLM backend for this CPU-only laptop; Ollama is an optional local backend. The embedding and NLI stages run locally.
- The supplied 316-claim evaluation CSV has blank human labels. Do not present final precision, recall, F1 or hallucination-rate results until the claims have been independently reviewed.

## If something fails

- `GROQ_API_KEY is not set`: confirm `.env` is in the project root and the key is on the `GROQ_API_KEY=` line.
- `No index found` or incomplete index: check that `data/index/faiss.index`, `data/index/chunks.jsonl` and `data/index/meta.json` exist.
- Slow first run: model downloads and first model loading take longer than later runs. Do not rebuild the index unless the embedding model or corpus changes.
- Model/API connection error: confirm Internet access and run `python -m satyameter.cli check-llm` from the activated environment.
- Package import error: run the setup script again from the project root.


## Run the complete four-mode academic evaluation

The current evaluation runner uses all 24 questions across the four sidebar modes. It writes a new file and does not overwrite the older 316-row legacy file:

```powershell
.\.venv\Scripts\python.exe -m satyameter.cli eval-run
```

Review each row in `data\eval\claims_to_label_four_modes.csv` against independent reliable sources and enter `1` (correct) or `0` (incorrect) in `human_ok`. Leave genuinely undecidable or unreviewed claims blank. The unguarded baseline intentionally has no `verifier_status`; label its claims manually anyway.

Then calculate the report:

```powershell
.\.venv\Scripts\python.exe -m satyameter.cli eval-score
```

This calculates four-mode factual accuracy from human labels and verifier precision/recall/F1 only for modes that actually run a verifier. Do not use dashboard Faithfulness Score or MNLI benchmark accuracy as a substitute for end-to-end factual accuracy. See `data\eval\README.md`.
