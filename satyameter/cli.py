"""Command line entry point.

    python -m satyameter.cli fetch            # download the Wikipedia corpus
    python -m satyameter.cli build-index      # chunk + embed + save FAISS index
    python -m satyameter.cli search "query"   # retrieval only, no LLM
    python -m satyameter.cli check-llm        # test the Groq key / list models
    python -m satyameter.cli ask "question"   # full retrieve -> generate pipeline
    python -m satyameter.cli verify "question"      # ask, then fact-check the answer claim by claim
    python -m satyameter.cli check-claim "claim"    # fact-check one statement against the knowledge base
    python -m satyameter.cli eval-run         # generate claims to hand-label (data/eval/)
    python -m satyameter.cli eval-score       # compute metrics from the labelled CSV
    streamlit run app/streamlit_app.py        # the dashboard
"""

from __future__ import annotations

import argparse
import json
import sys

from satyameter.config import get_settings


def _embedder(settings):
    from satyameter.retrieval.index import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(settings.embed_model)


def cmd_fetch(args) -> int:
    from satyameter.ingestion.wikipedia import download_corpus, read_titles

    s = get_settings()
    titles = read_titles(s.seed_titles)
    print(f"Fetching up to {args.limit or len(titles)} of {len(titles)} articles...")
    ok, failed = download_corpus(titles, s.raw_dir, limit=args.limit)
    print(f"Done: {ok} articles available, {len(failed)} failed.")
    if failed:
        print("Failed titles:", ", ".join(failed))
    return 0 if ok else 1


def cmd_build_index(args) -> int:
    from satyameter.ingestion.chunker import chunk_article
    from satyameter.ingestion.wikipedia import slugify
    from satyameter.retrieval.index import VectorIndex

    s = get_settings()
    files = sorted(s.raw_dir.glob("*.json"))
    if not files:
        print("No articles found. Run: python -m satyameter.cli fetch")
        return 1
    chunks = []
    for path in files:
        article = json.loads(path.read_text(encoding="utf-8"))
        chunks.extend(
            chunk_article(
                article["title"],
                article["url"],
                article["text"],
                slug=slugify(article["title"]),
                max_words=s.chunk_words,
                overlap_words=s.chunk_overlap,
            )
        )
    print(f"{len(files)} articles -> {len(chunks)} chunks. Embedding (first run downloads the model)...")
    index = VectorIndex.build(chunks, _embedder(s))
    index.save(s.index_dir, embed_model=s.embed_model)
    print(f"Index saved to {s.index_dir}")
    return 0


def cmd_search(args) -> int:
    from satyameter.retrieval.index import VectorIndex

    s = get_settings()
    index = VectorIndex.load(s.index_dir, _embedder(s))
    for hit in index.search(args.query, k=args.k):
        c = hit.chunk
        print(f"\n#{hit.rank}  score={hit.score:.3f}  {c.doc_title} - {c.section}")
        print(f"    {c.text[:300]}{'...' if len(c.text) > 300 else ''}")
    return 0


def cmd_check_llm(args) -> int:
    import time

    from satyameter.llm import get_llm

    s = get_settings()
    llm = get_llm(s, use_cache=False)
    print(f"Backend/model: {llm.name}")
    start = time.perf_counter()
    reply = llm.generate("You are a helpful assistant.", "Reply with the single word: ready")
    print(f"Reply: {reply!r}  ({time.perf_counter() - start:.1f}s)")
    return 0 if reply else 1


def cmd_ask(args) -> int:
    import time

    from satyameter.generation.rag import answer_question
    from satyameter.llm import get_llm
    from satyameter.retrieval.index import VectorIndex

    s = get_settings()
    index = VectorIndex.load(s.index_dir, _embedder(s))
    llm = get_llm(s)
    start = time.perf_counter()
    result = answer_question(args.question, index, llm, k=args.k)
    elapsed = time.perf_counter() - start
    print(f"\nQ: {result.question}")
    if result.rewritten_query:
        print(f"Retrieval query: {result.rewritten_query}")
    print(f"\nA: {result.answer}\n\nSources:")
    for number, hit in enumerate(result.hits, start=1):
        print(f"  [{number}] {hit.chunk.doc_title} - {hit.chunk.section}  (score {hit.score:.3f})")
        print(f"      {hit.chunk.url}")
    print(f"\n({result.model}, {elapsed:.1f}s)")
    return 0


LABELS = {"SUPPORTED": "[SUPPORTED]   ", "CONTRADICTED": "[CONTRADICTED]", "NOT_FOUND": "[NOT FOUND]   "}


def _print_evidence(verdict) -> None:
    best = verdict.best
    if best is None:
        print("      (no evidence retrieved)")
        return
    c, sc = best.chunk, best.scores
    print(f"      evidence: {c.doc_title} - {c.section}  ({c.url})")
    print(f"      Active verifier: entail={sc.entailment:.3f} contradict={sc.contradiction:.3f} neutral={sc.neutral:.3f}")
    for model_name, model_score in getattr(best, "model_scores", {}).items():
        print(
            f"      {model_name}: entail={model_score.entailment:.3f} "
            f"contradict={model_score.contradiction:.3f} neutral={model_score.neutral:.3f}"
        )
    if best.retrieval_score is not None:
        print(f"      retrieval: hybrid={best.retrieval_score:.3f} lexical={best.lexical_score or 0.0:.3f}")
    print(f"      \"{c.text[:220]}{'...' if len(c.text) > 220 else ''}\"")
    for context in verdict.best.context_chunks:
        print(f"      adjacent context: {context.doc_title} - {context.section}")
        print(f"      \"{context.text[:180]}{'...' if len(context.text) > 180 else ''}\"")


def cmd_verify(args) -> int:
    from satyameter.generation.rag import answer_question
    from satyameter.llm import get_llm
    from satyameter.retrieval.index import VectorIndex
    from satyameter.verification.factory import build_deberta_verifier
    from satyameter.verification.verifier import verify_answer

    s = get_settings()
    index = VectorIndex.load(s.index_dir, _embedder(s))
    llm = get_llm(s)
    nli = build_deberta_verifier(s)
    print(f"Verifier: {nli.description}")
    rag = answer_question(args.question, index, llm, k=s.top_k)
    print(f"\nQ: {rag.question}\n\nA: {rag.answer}\n")
    result = verify_answer(rag, index, llm, nli, claim_k=s.claim_k, max_evidence=s.max_evidence)
    if rag.rewritten_query:
        print(f"Retrieval query: {rag.rewritten_query}\n")
    if not result.verdicts:
        print("No factual claims to verify.")
        return 0
    print("Claim-by-claim verification:")
    for verdict in result.verdicts:
        print(f"\n  {LABELS[verdict.status.value]} {verdict.claim}")
        if verdict.note:
            print(f"      note: {verdict.note}")
        _print_evidence(verdict)
    fmt = lambda v: "n/a" if v is None else f"{v:.0%}"
    print(
        f"\nFaithfulness: {fmt(result.faithfulness)}   "
        f"Contradicted: {fmt(result.contradiction_rate)}   "
        f"Coverage: {fmt(result.coverage)}   ({result.latency_s:.1f}s)"
    )
    return 0


def cmd_check_claim(args) -> int:
    from satyameter.retrieval.index import VectorIndex
    from satyameter.verification.factory import build_deberta_verifier
    from satyameter.verification.verifier import verify_claim

    s = get_settings()
    index = VectorIndex.load(s.index_dir, _embedder(s))
    verifier = build_deberta_verifier(s)
    print(f"Verifier: {verifier.description}")
    verdict = verify_claim(
        args.claim, index, verifier,
        claim_k=args.k, max_evidence=s.max_evidence
    )
    print(f"\n{LABELS[verdict.status.value]} {verdict.claim}")
    if verdict.note:
        print(f"      note: {verdict.note}")
    _print_evidence(verdict)
    print(f"\nChecked {len(verdict.evidence)} evidence chunks:")
    for e in verdict.evidence:
        print(
            f"  entail={e.scores.entailment:.2f} contradict={e.scores.contradiction:.2f}  "
            f"{e.chunk.doc_title} - {e.chunk.section}"
        )
    return 0


def cmd_eval_run(args) -> int:
    from satyameter.evaluation.run import read_questions, run_eval, write_rows
    from satyameter.pipeline import Satyameter

    s = get_settings()
    # Keep the legacy three-condition CSV (and any labels it contains) untouched.
    out = s.eval_dir / "claims_to_label_four_modes.csv"
    if out.exists() and not args.force:
        print(f"{out} already exists (it may hold human labels). Use --force to overwrite this four-mode file.")
        return 1
    questions = read_questions(s.eval_dir / "questions.csv", limit=args.limit)
    if not questions:
        print("No evaluation questions were selected. Check data/eval/questions.csv and --limit.")
        return 1
    print(f"Running {len(questions)} questions across all four modes ({len(questions) * 4} runs).")
    print("CNN modes require a compatible trained TextCNN checkpoint.")
    rows = run_eval(Satyameter(s), questions)
    write_rows(out, rows)
    print(f"\nWrote {len(rows)} claim rows to {out}")
    print("Review each claim against an independent reliable source; enter 1 for correct or 0 for incorrect in human_ok.")
    print("The unguarded baseline has no verifier_status by design; label its claims manually as well.")
    return 0


def cmd_eval_score(args) -> int:
    from satyameter.evaluation.score import accuracy_svg, format_report, load_rows, summarize_eval

    s = get_settings()
    four_mode_path = s.eval_dir / "claims_to_label_four_modes.csv"
    legacy_path = s.eval_dir / "claims_to_label.csv"
    path = four_mode_path if four_mode_path.exists() else legacy_path
    if not path.exists():
        print(f"No evaluation claims file at {four_mode_path}. Run: python -m satyameter.cli eval-run")
        return 1
    summary = summarize_eval(load_rows(path))
    if summary["n_labelled"] == 0:
        print("No human-labelled rows yet. Fill the human_ok column with 1 or 0 first.")
        return 1
    report = format_report(summary)
    print(report)
    report_path = s.eval_dir / ("results_four_modes.md" if path == four_mode_path else "results.md")
    report_path.write_text(report + "\n", encoding="utf-8")
    chart_path = s.eval_dir / ("four_mode_accuracy.svg" if path == four_mode_path else "accuracy.svg")
    chart_path.write_text(accuracy_svg(summary), encoding="utf-8")
    print(f"\nSaved to {report_path}")
    print(f"Saved factual-accuracy chart to {chart_path}")
    return 0


def cmd_doctor(args) -> int:
    """Validate dependencies, packaged data, index integrity and model readiness."""
    import csv
    import importlib.util
    import os
    import platform

    s = get_settings()
    checks: list[tuple[str, str, str]] = []  # (name, status, severity)
    checks.append(("Python", platform.python_version(), "ok"))
    modules = [
        "numpy", "faiss", "sentence_transformers", "transformers", "torch",
        "streamlit", "dotenv", "requests",
    ]
    if s.llm_backend == "groq":
        modules.append("groq")
    for module in modules:
        available = importlib.util.find_spec(module) is not None
        checks.append((f"Python package: {module}", "installed" if available else "MISSING",
                       "ok" if available else "error"))

    # Validate article JSON and the chunk/index metadata without loading any models.
    raw_files = sorted(s.raw_dir.glob("*.json")) if s.raw_dir.exists() else []
    invalid_articles = []
    for path in raw_files:
        try:
            article = json.loads(path.read_text(encoding="utf-8"))
            if not all(isinstance(article.get(key), str) and article[key].strip()
                       for key in ("title", "url", "text")):
                raise ValueError("missing title/url/text")
        except Exception as exc:
            invalid_articles.append(f"{path.name}: {exc}")
    if raw_files and not invalid_articles:
        checks.append(("Knowledge-base articles", f"{len(raw_files)} valid JSON articles", "ok"))
    elif invalid_articles:
        checks.append(("Knowledge-base articles", "INVALID: " + "; ".join(invalid_articles[:3]), "error"))
    else:
        checks.append(("Knowledge-base articles", "MISSING", "error"))

    chunks_path = s.index_dir / "chunks.jsonl"
    meta_path = s.index_dir / "meta.json"
    index_path = s.index_dir / "faiss.index"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = []
        chunk_ids = set()
        with chunks_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                item = json.loads(line)
                if not all(item.get(key) for key in ("chunk_id", "doc_title", "url", "section", "text")):
                    raise ValueError(f"chunk metadata line {line_number} is incomplete")
                chunk_id = item["chunk_id"]
                if chunk_id in chunk_ids:
                    raise ValueError(f"duplicate chunk_id {chunk_id!r}")
                chunk_ids.add(chunk_id)
                chunks.append(item)
        expected_count = int(meta.get("num_chunks", -1))
        if expected_count != len(chunks):
            raise ValueError(f"meta.json declares {expected_count} chunks, chunks.jsonl contains {len(chunks)}")
        if meta.get("embed_model") != s.embed_model:
            raise ValueError(
                f"index uses embedding model {meta.get('embed_model')!r}, but configuration requests {s.embed_model!r}"
            )
        if not index_path.is_file() or index_path.stat().st_size == 0:
            raise ValueError("FAISS binary index is missing or empty")
        checks.append(("Chunk metadata", f"{len(chunks):,} valid unique chunks", "ok"))
        if importlib.util.find_spec("faiss") is not None:
            import faiss
            faiss_index = faiss.read_index(str(index_path))
            if faiss_index.ntotal != len(chunks):
                raise ValueError(
                    f"FAISS contains {faiss_index.ntotal} vectors; chunk metadata contains {len(chunks)}"
                )
            if meta.get("dimension") is not None and int(meta["dimension"]) != faiss_index.d:
                raise ValueError("FAISS vector dimension does not match meta.json")
            checks.append(("FAISS index integrity", f"{faiss_index.ntotal:,} vectors, dimension {faiss_index.d}", "ok"))
        else:
            checks.append(("FAISS index integrity", "NOT CHECKED: faiss-cpu is not installed", "error"))
    except Exception as exc:
        checks.append(("Knowledge index integrity", f"INVALID: {exc}", "error"))

    questions_path = s.eval_dir / "questions.csv"
    try:
        with questions_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"qid", "qtype", "question"}
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"missing columns {sorted(missing)}")
            questions = list(reader)
        if not questions or any(not row.get("question", "").strip() for row in questions):
            raise ValueError("question list is empty or contains blank questions")
        qids = [row["qid"] for row in questions]
        if len(qids) != len(set(qids)):
            raise ValueError("duplicate question IDs")
        checks.append(("Evaluation question set", f"{len(questions)} valid questions", "ok"))
    except Exception as exc:
        checks.append(("Evaluation question set", f"INVALID: {exc}", "error"))

    from satyameter.verification.textcnn import TextCNN
    cnn = TextCNN(s.textcnn_checkpoint, s.textcnn_vocab, cpu_threads=s.cpu_threads)
    if cnn.available:
        checks.append(("TextCNN NLI mode", "compatible trained checkpoint and vocabulary", "ok"))
    else:
        message = cnn.compatibility_message
        severity = "error" if "missing" in message.lower() or "older pair encoder" in message.lower() or "could not be validated" in message.lower() else "warn"
        checks.append(("TextCNN NLI mode", f"NOT READY: {message}", severity))

    benchmark_path = s.root / "models" / "nli_comparison.json"
    if benchmark_path.is_file():
        try:
            benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
            metrics = benchmark.get("metrics", {})
            cnn_metric = metrics.get("TextCNN (standalone)", {})
            if not cnn_metric or cnn_metric.get("examples", 0) <= 0:
                raise ValueError("TextCNN benchmark metrics are missing")
            checks.append((
                "Saved MNLI benchmark",
                f"TextCNN accuracy {cnn_metric['accuracy']:.1%} on {cnn_metric['examples']:,} examples (general NLI only)",
                "ok",
            ))
        except Exception as exc:
            checks.append(("Saved MNLI benchmark", f"INVALID: {exc}", "warn"))
    else:
        checks.append(("Saved MNLI benchmark", "not present (optional)", "info"))

    checks.append(("DeBERTa NLI configuration", f"configured model: {s.nli_model}; weights load on first use", "ok"))
    try:
        d_weight, c_weight = s.normalized_ensemble_weights
        checks.append((
            "Verifier selection",
            "Guarded RAG=RAG+DeBERTa; CNN Verification=RAG+TextCNN; Unguarded=none; "
            f"Guarded RAG + CNN={d_weight:.0%} DeBERTa/{c_weight:.0%} TextCNN probability blend",
            "ok",
        ))
    except ValueError as exc:
        checks.append(("Verifier selection", f"INVALID ensemble weights: {exc}", "error"))
    checks.append(("LLM backend", s.llm_backend, "ok"))
    if s.llm_backend == "groq":
        key_configured = bool(os.getenv("GROQ_API_KEY"))
        checks.append(("Groq API key", "configured" if key_configured else "MISSING", "ok" if key_configured else "error"))
    elif s.llm_backend == "ollama":
        checks.append(("Ollama model", s.ollama_model, "ok"))

    print("Satyameter environment and release-integrity check\n")
    failed = False
    for name, status, severity in checks:
        tag = {"ok": "[OK]", "info": "[INFO]", "warn": "[WARN]", "error": "[ERROR]"}[severity]
        print(f"{tag} {name}: {status}")
        failed = failed or severity == "error"
    print("\nNote: this offline check validates local files and configuration; first model use may need Hugging Face downloads and a live Groq/Ollama request needs network access.")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="satyameter")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download Wikipedia articles")
    p.add_argument("--limit", type=int, default=None, help="only the first N titles")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("build-index", help="chunk, embed and save the index")
    p.set_defaults(func=cmd_build_index)

    p = sub.add_parser("search", help="retrieval only")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("check-llm", help="test the LLM connection")
    p.set_defaults(func=cmd_check_llm)

    p = sub.add_parser("ask", help="retrieve and generate a cited answer")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=5)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("verify", help="ask a question, then verify the answer claim by claim")
    p.add_argument("question")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("check-claim", help="verify a single statement")
    p.add_argument("claim")
    p.add_argument("-k", type=int, default=3)
    p.set_defaults(func=cmd_check_claim)

    p = sub.add_parser("eval-run", help="generate claims for hand-labelling")
    p.add_argument("--limit", type=int, default=None, help="only the first N questions")
    p.add_argument("--force", action="store_true", help="overwrite an existing labelling file")
    p.set_defaults(func=cmd_eval_run)

    p = sub.add_parser("eval-score", help="compute metrics from labelled claims")
    p.set_defaults(func=cmd_eval_score)

    p = sub.add_parser("doctor", help="check installed packages and project files")
    p.set_defaults(func=cmd_doctor)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
