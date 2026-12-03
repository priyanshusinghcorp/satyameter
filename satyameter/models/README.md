# TextCNN model files

After training, this folder contains:

- `textcnn_nli.pt` — trained PyTorch TextCNN weights and metadata, including `encoding_version`.
- `textcnn_vocab.json` — token-to-ID vocabulary used by those weights.

These generated model files are not included in the source ZIP. Train them locally using `docs/TEXTCNN_SETUP.md`. Keep the two files together; the vocabulary must match the checkpoint. A checkpoint trained with the legacy encoder is intentionally rejected because that encoder could truncate the hypothesis before inference.

The Streamlit dashboard has four modes. Guarded RAG uses RAG generation + DeBERTa NLI. CNN Verification uses direct LLM generation followed by claim-evidence retrieval + TextCNN NLI. Unguarded baseline performs direct generation only, with no retrieval or verification. Guarded RAG + CNN combines RAG generation with a 90% DeBERTa / 10% TextCNN weighted soft-voting verifier. The combined probability distribution uses shared thresholds and has no separate component veto. CNN Verification remains TextCNN-only. Both CNN-related modes require a compatible checkpoint.

`nli_comparison.json` is a benchmark snapshot supplied from the developer's
MNLI validation run. It reports standalone TextCNN and DeBERTa results on
3,000 `validation_mismatched` examples. It is general NLI benchmark data, not
Satyameter-domain factual accuracy. The dashboard uses it only as a transparent
model-quality notice; it is not used to set the end-user's verdicts.
