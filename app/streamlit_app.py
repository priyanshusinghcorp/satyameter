"""Satyameter web dashboard. Run with: python -m streamlit run app/streamlit_app.py"""

from __future__ import annotations

import html
import logging
import os
import sys
import time
from urllib.parse import quote, urlsplit, urlunsplit
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from satyameter.config import get_settings
from satyameter.modes import MODE_CONFIGS, get_mode_config
from satyameter.storage import SQLiteStore, format_ist_timestamp
from satyameter.verification.verifier import (
    Status, Thresholds, is_negated, order_evidence_for_display, rethreshold,
)
from satyameter.verification.textcnn import TextCNN

st.set_page_config(
    page_title="Satyameter | Evidence-first AI",
    page_icon="✅",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Streamlit Cloud secrets are supported, while local development uses .env.
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ.setdefault("GROQ_API_KEY", st.secrets["GROQ_API_KEY"])
except Exception:
    pass

settings = get_settings()
logger = logging.getLogger(__name__)
MAX_SESSION_RUNS_PER_HOUR = 10
SESSION_WINDOW_SECONDS = 60 * 60

# A light theme with clearer spacing and less visual noise.
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(120, 135, 155, .18);}
    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(120, 135, 155, .18);
        border-radius: 14px;
        padding: 14px 16px;
    }
    [data-testid="stMetricLabel"] p {font-size: .82rem;}
    [data-testid="stMetricValue"] {font-size: 1.65rem;}
    div.stButton > button[kind="primary"] {
        border-radius: 10px; min-height: 2.8rem; font-weight: 650;
    }
    div.stButton > button {border-radius: 9px;}
    [data-testid="stExpander"] {border-radius: 11px;}
    [data-testid="stAlert"] {border-radius: 11px;}
    .satyameter-eyebrow {
        color: #3978ae; font-size: .72rem; font-weight: 750;
        letter-spacing: .17em; text-transform: uppercase; margin-bottom: .35rem;
    }
    .satyameter-subtitle {color: var(--text-color); opacity: .72; font-size: 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def clear_verification_state() -> None:
    """Prevent a previous result from appearing under a newly edited request."""
    for key in (
        "answer", "verification", "mode", "total_elapsed", "run_id",
        "verifier_description", "verifier_key",
    ):
        st.session_state.pop(key, None)


def sync_example_question() -> None:
    """Copy a selected sample into the question box and clear stale results."""
    selected = st.session_state.get("example_choice", "Choose an example…")
    st.session_state["question_input"] = (
        "" if selected == "Choose an example…" else selected
    )
    clear_verification_state()


def safe_source_url(value: str | None) -> str | None:
    """Only show links to HTTPS Wikipedia pages from the bundled corpus."""
    if not value:
        return None
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (host == "wikipedia.org" or host.endswith(".wikipedia.org")):
        return None
    if parsed.username or parsed.password or port not in (None, 443):
        return None
    # Keep only the validated host and safely encode the path before putting
    # the URL inside a Markdown link. Query strings and fragments are not needed.
    safe_path = quote(parsed.path, safe="/%:@-._~!$&'*+,;=%")
    return urlunsplit(("https", host, safe_path, "", ""))


def recent_session_requests() -> list[float]:
    """Return this browser session's run times from the last hour."""
    now = time.time()
    history = st.session_state.get("request_history", [])
    history = [stamp for stamp in history if now - stamp < SESSION_WINDOW_SECONDS]
    st.session_state["request_history"] = history
    return history


def record_session_request() -> None:
    history = recent_session_requests()
    history.append(time.time())
    st.session_state["request_history"] = history


STATUS_META = {
    Status.SUPPORTED: {"label": "SUPPORTED", "color": "#16865b", "icon": "✓"},
    Status.CONTRADICTED: {"label": "CONTRADICTED", "color": "#c44747", "icon": "×"},
    Status.NOT_FOUND: {"label": "NOT FOUND IN KNOWLEDGE BASE", "color": "#a87519", "icon": "?"},
}
EXAMPLES = [
    "Who discovered penicillin and when?",
    "Who created the Python programming language?",
    "What did Marie Curie win Nobel Prizes for?",
    "What is the highest mountain on Earth and how tall is it?",
    "What was the Apollo 11 mission?",
    "When did Albert Einstein win the Nobel Prize in Chemistry?",
    "What is the capital of Atlantis?",
]


@st.cache_resource
def get_textcnn_probe():
    return TextCNN(settings.textcnn_checkpoint, settings.textcnn_vocab, cpu_threads=settings.cpu_threads)


@st.cache_resource(show_spinner="Loading the retrieval, language and verification models…")
def load_pipeline():
    from satyameter.pipeline import Satyameter

    # Share the checkpoint probe with the pipeline to avoid loading the
    # TextCNN checkpoint payload twice on low-memory laptops.
    return Satyameter(textcnn=get_textcnn_probe())


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def load_saved_nli_benchmark() -> dict:
    """Load the most recently saved standalone MNLI comparison, if present."""
    benchmark_path = settings.root / "models" / "nli_comparison.json"
    if not benchmark_path.is_file():
        return {}
    try:
        import json
        payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", {})
        return metrics if isinstance(metrics, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def render_verdict(verdict, verifier_label: str) -> None:
    meta = STATUS_META[verdict.status]
    st.markdown(
        f"<div style='display:flex;align-items:center;gap:10px;margin:10px 0 5px'>"
        f"<span style='display:inline-block;background:{meta['color']};color:white;"
        f"padding:4px 9px;border-radius:5px;font-size:11px;font-weight:700;letter-spacing:.4px'>"
        f"{meta['icon']} {meta['label']}</span>"
        f"<span style='font-weight:550'>{html.escape(verdict.claim)}</span></div>",
        unsafe_allow_html=True,
    )

    if verdict.status is Status.CONTRADICTED and is_negated(verdict.claim):
        st.warning(
            "This claim contains a negation. NLI models can misread absence and negative wording; "
            "inspect the evidence before treating this as a definite falsehood."
        )

    if verdict.evidence:
        with st.expander(f"Inspect evidence ({len(verdict.evidence)} passages · strongest verdict evidence first)"):
            ordered_evidence = order_evidence_for_display(verdict)
            for number, evidence in enumerate(ordered_evidence, start=1):
                chunk, scores = evidence.chunk, evidence.scores
                if evidence is verdict.best:
                    if verdict.status is Status.SUPPORTED:
                        st.success("Decision evidence: this passage produced the strongest entailment score.")
                    elif verdict.status is Status.CONTRADICTED:
                        st.warning("Decision evidence: this passage produced the strongest contradiction score.")
                    else:
                        st.info("Best available candidate: its entailment score is still below the support threshold.")
                source_url = safe_source_url(chunk.url)
                heading = (
                    f"**Passage {number}: {html.escape(chunk.doc_title)} — "
                    f"{html.escape(chunk.section)}**"
                )
                st.markdown(
                    heading + (f"  ·  [Open source]({source_url})" if source_url else "")
                )
                retrieval_label = {
                    "claim": "Claim-level semantic retrieval (hybrid reranking)",
                    "answer": "Question-level retrieved passage",
                    "lexical": "Exact keyword/date retrieval",
                }.get(evidence.source, "Hybrid evidence retrieval")
                st.caption(retrieval_label)
                st.caption(
                    f"{html.escape(verifier_label)} scores: entailment {scores.entailment:.3f} · "
                    f"contradiction {scores.contradiction:.3f} · neutral {scores.neutral:.3f}"
                )
                if evidence.model_scores:
                    model_parts = []
                    for model_name, model_score in evidence.model_scores.items():
                        model_parts.append(
                            f"{model_name}: E {model_score.entailment:.3f} / "
                            f"C {model_score.contradiction:.3f} / N {model_score.neutral:.3f}"
                        )
                    st.caption("Individual model scores · " + " · ".join(model_parts))
                if evidence.retrieval_score is not None:
                    st.caption(
                        f"Hybrid retrieval score {evidence.retrieval_score:.3f} · "
                        f"Lexical relevance {evidence.lexical_score:.3f}"
                        if evidence.lexical_score is not None
                        else f"Hybrid retrieval score {evidence.retrieval_score:.3f}"
                    )
                st.write(chunk.text)
                if evidence.context_chunks:
                    st.caption("Adjacent same-section context included for date/event verification:")
                    for context_chunk in evidence.context_chunks:
                        st.markdown(
                            f"**{html.escape(context_chunk.doc_title)} — "
                            f"{html.escape(context_chunk.section)}**"
                        )
                        st.write(context_chunk.text)
                if number != len(verdict.evidence):
                    st.divider()
    elif verdict.best is None:
        st.caption("No evidence passage was retrieved for this claim.")


# Sidebar controls
with st.sidebar:
    st.markdown("## SATYAMETER")
    st.caption("Evidence-first answer checking")
    st.divider()
    answer_mode = st.radio(
        "System mode",
        list(MODE_CONFIGS),
        help=(
            "Guarded RAG: a source-based answer checked with DeBERTa. "
            "CNN Verification: a direct answer checked with TextCNN. "
            "Unguarded baseline: a direct answer with no evidence check. "
            "Guarded RAG + CNN: a source-based answer checked with a weighted DeBERTa/TextCNN probability average."
        ),
        on_change=clear_verification_state,
    )
    mode_config = get_mode_config(answer_mode)
    rag_generation_mode = mode_config.guarded_generation
    run_verification = mode_config.verify_claims
    verifier_key = mode_config.verifier_model
    rewrite_enabled = st.checkbox(
        "Enable prompt rewriting", value=True, disabled=not rag_generation_mode,
        help="Rewrites the retrieval query while preserving names, dates and constraints.",
        on_change=clear_verification_state,
    )
    st.markdown("**Verification thresholds**")
    entail = st.slider(
        "Support threshold", 0.30, 0.99, 0.55, 0.01,
        disabled=not run_verification, key="shared_support_threshold",
    )
    contradict = st.slider(
        "Contradiction threshold", 0.30, 0.999, 0.90, 0.01,
        format="%.3f", disabled=not run_verification, key="shared_contradiction_threshold",
    )
    ceiling = st.slider(
        "Maximum entailment for contradiction", 0.05, 0.50, 0.20, 0.05,
        disabled=not run_verification, key="shared_entailment_ceiling",
    )
    thresholds = Thresholds(entail=entail, contradict=contradict, entail_ceiling=ceiling)
    st.caption(
        "Threshold changes re-score the current claims without another model call. History records "
        "the thresholds used when each run was saved."
        if run_verification else "Thresholds are inactive because the unguarded baseline performs no verification."
    )
    st.divider()
    st.markdown("**Runtime configuration**")
    st.caption(f"LLM backend: `{settings.llm_backend}`")
    st.caption(f"Embedding model: `{settings.embed_model}`")
    st.caption(f"DeBERTa NLI: `{settings.nli_model}`")
    cnn_probe = get_textcnn_probe()
    cnn_ready = cnn_probe.available
    st.caption(
        "TextCNN NLI: compatible checkpoint available"
        if cnn_ready else f"TextCNN NLI: unavailable — {cnn_probe.compatibility_message}"
    )
    ensemble_weights_valid = True
    if verifier_key in {"textcnn", "ensemble"}:
        if cnn_ready and verifier_key == "textcnn":
            st.success("Selected verifier: TextCNN only")
            saved_metrics = load_saved_nli_benchmark()
            cnn_metric = saved_metrics.get("TextCNN (standalone)", {})
            if cnn_metric.get("accuracy") is not None:
                st.warning(
                    "Latest saved MNLI mismatched benchmark for this TextCNN run: "
                    f"{cnn_metric['accuracy']:.1%} accuracy / "
                    f"{cnn_metric.get('macro_f1', 0.0):.1%} macro F1 "
                    f"({cnn_metric.get('examples', 0):,} examples). This is a general NLI benchmark, "
                    "not Satyameter-domain accuracy. CNN predictions are experimental and should be "
                    "reviewed against their evidence."
                )
        elif cnn_ready and verifier_key == "ensemble":
            try:
                d_weight, c_weight = settings.normalized_ensemble_weights
            except ValueError:
                ensemble_weights_valid = False
                st.error("At least one ensemble weight must be greater than zero. Update .env and restart the app.")
            else:
                st.success(
                    f"Selected verifier: {d_weight:.0%} DeBERTa + {c_weight:.0%} TextCNN"
                )
            saved_metrics = load_saved_nli_benchmark()
            cnn_metric = saved_metrics.get("TextCNN (standalone)", {})
            if cnn_metric.get("accuracy") is not None:
                st.caption(
                    f"TextCNN reference MNLI benchmark: {cnn_metric['accuracy']:.1%} accuracy; "
                    "this is not Satyameter-domain accuracy."
                )
        else:
            st.error("CNN modes cannot run until a compatible TextCNN checkpoint is installed.")
    elif verifier_key == "deberta":
        st.success("Selected verifier: DeBERTa NLI only")
    else:
        st.info("Verification is disabled in the unguarded baseline.")
    st.caption(
        "The combined mode averages model probabilities before applying the thresholds. "
        "Its default weights are experimental and have not been calibrated on labelled project claims."
    )
    used_requests = len(recent_session_requests())
    st.caption(
        f"Session limit: {used_requests}/{MAX_SESSION_RUNS_PER_HOUR} runs in the last hour. "
        "This is a light per-session limit, not account-level protection."
    )
    st.caption("Designed for CPU inference")

# Page header
st.markdown(
    "<div style='padding:4px 0 10px'>"
    "<div class='satyameter-eyebrow'>Trust and verification layer</div>"
    "<h1 style='margin:0 0 5px;font-size:2.55rem;letter-spacing:-.035em'>Satyameter</h1>"
    "<div class='satyameter-subtitle'>See what an AI answer claims, which passages support it, and what is still uncertain.</div>"
    "</div>",
    unsafe_allow_html=True,
)
st.divider()

left, right = st.columns([3, 1])
with left:
    st.markdown("### Ask a factual question")
    if "question_input" not in st.session_state:
        st.session_state["question_input"] = ""
    example = st.selectbox(
        "Try a sample question", ["Choose an example…"] + EXAMPLES,
        label_visibility="collapsed", key="example_choice",
        on_change=sync_example_question,
    )
    question = st.text_area(
        "Your question",
        key="question_input",
        placeholder="e.g. Who discovered penicillin and when?",
        height=112,
        max_chars=settings.max_question_chars,
        label_visibility="collapsed",
        on_change=clear_verification_state,
    )
    st.caption(f"{len(question)}/{settings.max_question_chars} characters")
with right:
    st.markdown("### Processing pipeline")
    if answer_mode == "Unguarded baseline":
        pipeline_lines = "01&nbsp; Direct LLM answer<br>02&nbsp; No retrieval or verification"
    elif answer_mode == "CNN Verification":
        pipeline_lines = (
            "01&nbsp; Direct LLM answer (no RAG context)<br>02&nbsp; Claim extraction<br>"
            "03&nbsp; Hybrid claim evidence retrieval<br>04&nbsp; TextCNN verification only"
        )
    elif answer_mode == "Guarded RAG + CNN":
        pipeline_lines = (
            "01&nbsp; Query rewrite<br>02&nbsp; Evidence retrieval<br>03&nbsp; RAG answer generation<br>"
            "04&nbsp; Claim extraction<br>05&nbsp; Hybrid claim evidence retrieval<br>"
            "06&nbsp; Weighted DeBERTa + TextCNN probabilities<br>07&nbsp; Shared threshold decision"
        )
    else:
        pipeline_lines = (
            "01&nbsp; Query rewrite<br>02&nbsp; Evidence retrieval<br>03&nbsp; RAG answer generation<br>"
            "04&nbsp; Claim extraction<br>05&nbsp; Hybrid claim evidence retrieval<br>06&nbsp; DeBERTa NLI verification only"
        )
    st.markdown(
        f"<div style='font-size:13px;line-height:1.9;color:#8994a3'>{pipeline_lines}</div>",
        unsafe_allow_html=True,
    )

session_requests = recent_session_requests()
requests_remaining = MAX_SESSION_RUNS_PER_HOUR - len(session_requests)
question_too_long = len(question.strip()) > settings.max_question_chars
run_disabled = (
    not question.strip()
    or question_too_long
    or requests_remaining <= 0
    or (verifier_key in {"textcnn", "ensemble"} and not cnn_ready)
    or (verifier_key == "ensemble" and not ensemble_weights_valid)
)
run_clicked = st.button(
    "Run verification", type="primary",
    disabled=run_disabled,
    width="stretch",
)
if requests_remaining <= 0:
    st.warning("This browser session has reached its hourly run limit. Try again after the window resets.")
if run_clicked:
    record_session_request()
    try:
        with st.spinner("Running the selected Satyameter mode…"):
            started = time.perf_counter()
            pipe = load_pipeline()
            answer, verification = pipe.ask(
                question.strip(),
                guarded=rag_generation_mode,
                rewrite=rewrite_enabled,
                verifier_model=verifier_key or "deberta",
                run_verification=run_verification,
                thresholds=thresholds,
            )
            verifier_label = (
                pipe.get_verifier_description(verifier_key)
                if verifier_key is not None else None
            )
            total_elapsed = time.perf_counter() - started
            run_id = SQLiteStore(settings.history_path).save_run(
                answer, verification, answer_mode, verifier_model=verifier_label,
                thresholds=thresholds if run_verification else None,
                total_elapsed_s=total_elapsed,
            )
        st.session_state["answer"] = answer
        st.session_state["verification"] = verification
        st.session_state["mode"] = answer_mode
        st.session_state["total_elapsed"] = total_elapsed
        st.session_state["run_id"] = run_id
        st.session_state["verifier_description"] = verifier_label
        st.session_state["verifier_key"] = verifier_key
    except FileNotFoundError as exc:
        logger.exception("A required Satyameter project file is missing.")
        st.error("A required project file is missing.")
        st.info("Check that the bundled data/index and models folders are present. Rebuild the index only if it is incomplete.")
        with st.expander("Technical details"):
            st.code(str(exc))
    except Exception as exc:
        logger.exception("Satyameter could not complete a request.")
        message = str(exc).lower()
        if "rate limit" in message or "ratelimit" in message:
            st.error("The language-model service has reached its current rate limit. Wait a little and try again.")
        elif "groq" in message and ("api key" in message or "authentication" in message):
            st.error("The Groq key is missing or was not accepted. Check the app secrets or your local .env file.")
        else:
            st.error("Satyameter could not complete this request. Check the setup and try again.")
        with st.expander("Technical details"):
            st.code(str(exc)[:1200])

if "answer" in st.session_state:
    answer = st.session_state["answer"]
    original = st.session_state.get("verification")

    st.divider()
    st.markdown("### Generated answer")
    if answer.rewritten_query:
        with st.expander("Inspect prompt rewriting"):
            st.caption("Original question")
            st.write(answer.question)
            st.caption("Rewritten retrieval query")
            st.info(answer.rewritten_query)
    with st.container(border=True):
        st.markdown(answer.answer or "(The language model returned an empty answer.)")

    if original is None:
        st.info(
            "Unguarded baseline: no claim extraction, evidence retrieval or verification was run. "
            "This result is the direct LLM output."
        )
    else:
        result = rethreshold(
            original,
            thresholds,
        )
        st.markdown("### Verification overview")
        m1, m2, m3, m4 = st.columns(4)
        score_label = "Ensemble-supported claims" if verifier_key == "ensemble" else "Evidence-grounded score"
        m1.metric(score_label, percent(result.faithfulness))
        m2.metric("Contradicted claims", percent(result.contradiction_rate))
        m3.metric("Decidable claims", percent(result.coverage))
        m4.metric("Total claims", len(result.verdicts))

        if result.faithfulness is not None:
            score_text = (
                "Share of claims supported by the combined verifier"
                if verifier_key == "ensemble"
                else "Share of answer claims supported by retrieved evidence"
            )
            st.progress(result.faithfulness, text=score_text)
            if (
                verifier_key == "ensemble"
                and result.deberta_support_rate is not None
                and result.textcnn_support_rate is not None
            ):
                st.caption(
                    f"Component support rates: DeBERTa {result.deberta_support_rate:.1%} · "
                    f"TextCNN {result.textcnn_support_rate:.1%}. "
                    f"The combined decision uses {result.ensemble_deberta_weight:.0%}/"
                    f"{result.ensemble_textcnn_weight:.0%} averaged probabilities."
                )

        st.markdown("### Claim-level assessment")
        if not result.verdicts:
            st.info("No assessable factual claims were extracted. The answer may be empty or the knowledge base may not contain the requested information.")
        else:
            for verdict in result.verdicts:
                with st.container(border=True):
                    render_verdict(
                        verdict, st.session_state.get("verifier_description", "Selected verifier")
                    )
                    if verdict.status is Status.NOT_FOUND:
                        st.caption(
                            "The current knowledge base did not provide enough evidence for this claim. "
                            "That does not mean the claim is false."
                        )

    st.markdown("### Retrieved sources")
    if answer.hits:
        for i, hit in enumerate(answer.hits, start=1):
            chunk = hit.chunk
            with st.expander(f"[{i}] {chunk.doc_title} — {chunk.section}  |  similarity {hit.score:.3f}"):
                st.write(chunk.text)
                source_url = safe_source_url(chunk.url)
                if source_url:
                    st.markdown(f"[Open source article]({source_url})")
    elif original is not None and st.session_state.get("mode") == "CNN Verification":
        st.caption(
            "No question-level RAG passages were supplied during generation. "
            "Evidence for each claim is retrieved separately and shown inside its claim assessment."
        )
    else:
        st.caption("No question-level retrieval was performed in this mode.")

    verification_label = st.session_state.get("verifier_description") or "Not run"
    st.caption(
        f"Mode: {st.session_state.get('mode', '—')}  ·  "
        f"Generation model: {answer.model}  ·  "
        f"Verification model: {verification_label}  ·  "
        f"Total runtime: {st.session_state.get('total_elapsed', 0):.1f}s  ·  "
        f"Run ID: {st.session_state.get('run_id', '—')}"
    )
    if original is not None:
        st.warning(
            "Interpretation: Supported means the retrieved passage entails the claim. "
            "Contradicted means the model detected conflicting evidence. Not Found means adequate "
            "support was not located. Not Found does not prove a claim is false, and this score is "
            "evidence-grounded faithfulness—not a guarantee of truth."
        )

# Local run history
with st.expander("Recent local run history"):
    try:
        history = SQLiteStore(settings.history_path).recent_runs(10)
        if history:
            st.dataframe(
                [
                    {
                        "Run": row["run_id"],
                        "Date & Time (IST)": format_ist_timestamp(row["created_at"]),
                        "Mode": row["mode"],
                        "Generation model": row.get("model") or "Unknown",
                        "Verification model": (
                            row.get("verifier_model")
                            or ("None (baseline; not run)" if row.get("mode") == "Unguarded baseline" and row.get("faithfulness") is None
                                else "Not recorded (older run)")
                        ),
                        "Support threshold": (
                            f"{row['support_threshold']:.2f}" if row.get("support_threshold") is not None else "—"
                        ),
                        "Contradiction threshold": (
                            f"{row['contradiction_threshold']:.2f}" if row.get("contradiction_threshold") is not None else "—"
                        ),
                        "Runtime (s)": (
                            f"{row['total_elapsed_s']:.1f}" if row.get("total_elapsed_s") is not None else "—"
                        ),
                        "Ensemble weights": (
                            f"{row['ensemble_deberta_weight']:.0%}/{row['ensemble_textcnn_weight']:.0%}"
                            if row.get("ensemble_deberta_weight") is not None
                            and row.get("ensemble_textcnn_weight") is not None else "—"
                        ),
                        "Question": row["question"],
                        "Grounded score": percent(row["faithfulness"]),
                        "Claims assessed": (
                            row.get("claim_count", 0)
                            if row.get("verifier_model")
                            else ("Not run" if row.get("mode") == "Unguarded baseline" and row.get("faithfulness") is None
                                  else "Not recorded")
                        ),
                    }
                    for row in history
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("Completed runs appear here. On Streamlit Community Cloud, local history may reset when the app restarts or is redeployed.")
    except Exception as exc:
        st.caption(f"History is not available: {exc}")

with st.expander("About this project and its limits"):
    st.write(
        "Satyameter searches a curated, English-language Wikipedia collection. It does not search "
        "the whole web, and its knowledge base is not updated automatically. A claim marked "
        "Not Found may still be true; the supplied passages may simply not say enough."
    )
    st.write(
        "The TextCNN benchmark is lower than the DeBERTa benchmark in the supplied MNLI comparison. "
        "The combined mode is kept as an experiment, not as proof that combining the models improves accuracy."
    )

st.divider()
st.caption(
    "Satyameter is an academic project. Check the cited passages before relying on an important claim. "
    "The local history database may be cleared by a Streamlit Cloud restart or redeployment."
)
