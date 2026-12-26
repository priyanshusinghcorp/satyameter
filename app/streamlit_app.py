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

import streamlit as st  # pyright: ignore[reportMissingImports]

from satyameter.config import get_settings
from satyameter.layer import overall_verdict
from satyameter.modes import MODE_CONFIGS, get_mode_config
from satyameter.storage import SQLiteStore, format_ist_timestamp
from satyameter.ingestion.live_wikipedia import fetch_live_wikipedia_chunks
from satyameter.ingestion.user_source import make_user_source_chunks
from satyameter.retrieval.augmented import AugmentedSearchIndex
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
    for name in ("GROQ_API_KEY", "GROQ_MODEL", "LLM_BACKEND", "NLI_MODEL", "WIKI_CONTACT"):
        if name in st.secrets and str(st.secrets[name]).strip():
            os.environ.setdefault(name, str(st.secrets[name]).strip())
except Exception:
    pass

settings = get_settings()
logger = logging.getLogger(__name__)
MAX_USER_SOURCE_CHARS = 20_000

# Keep the layout simple and let Streamlit colors come from config.toml.
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.45rem; padding-bottom: 3rem; max-width: 1320px;}
    [data-testid="stSidebar"] {border-right: 1px solid var(--st-border-color);}
    [data-testid="stSidebar"] > div {padding-top: 1.25rem;}
    [data-testid="stMetric"] {
        background: var(--st-secondary-background-color);
        border: 1px solid var(--st-border-color);
        border-radius: 14px;
        padding: 13px 15px;
    }
    [data-testid="stMetricLabel"] p {font-size: .79rem; letter-spacing: .015em;}
    [data-testid="stMetricValue"] {font-size: 1.58rem; font-weight: 700;}
    div.stButton > button[kind="primary"] {
        border-radius: 10px; min-height: 2.9rem; font-weight: 700;
        box-shadow: 0 4px 13px rgba(30, 32, 36, .10);
    }
    div.stButton > button {border-radius: 9px;}
    [data-testid="stExpander"] {border-radius: 12px; border-color: var(--st-border-color);}
    [data-testid="stAlert"] {border-radius: 11px;}
    [data-testid="stTabs"] button {font-weight: 650;}
    [data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {border-radius: 10px;}
    .satyameter-hero {
        padding: 1.3rem 1.5rem 1.35rem;
        border: 1px solid var(--st-border-color);
        border-radius: 18px;
        background: linear-gradient(112deg, var(--st-secondary-background-color), var(--st-background-color));
        margin-bottom: .85rem;
        box-shadow: 0 7px 22px rgba(30, 32, 36, .045);
    }
    .satyameter-mark {
        color: var(--st-text-color); opacity: .58; font-size: .68rem; font-weight: 800;
        letter-spacing: .19em; text-transform: uppercase; margin-bottom: .34rem;
    }
    .satyameter-title {font-size: 2.55rem; line-height: 1.05; font-weight: 790; letter-spacing: -.05em; margin: 0;}
    .satyameter-tagline {
        display: inline-flex; align-items: center; margin-top: .72rem;
        padding: .32rem .65rem; border: 1px solid var(--st-border-color);
        border-radius: 999px; background: var(--st-secondary-background-color);
        color: var(--st-primary-color); font-size: .67rem; font-weight: 800;
        letter-spacing: .105em; text-transform: uppercase;
    }
    .satyameter-subtitle {color: var(--st-text-color); opacity: .78; font-size: .96rem; margin-top: .62rem;}
    .satyameter-panel-note {font-size: .87rem; color: var(--st-text-color); opacity: .76; line-height: 1.7;}
    .satyameter-small-label {font-size: .72rem; color: var(--st-text-color); opacity: .58; letter-spacing: .08em; text-transform: uppercase;}
    </style>
    """,
    unsafe_allow_html=True,
)


def clear_verification_state() -> None:
    """Prevent a previous result from appearing under a newly edited request."""
    for key in (
        "answer", "verification", "mode", "input_kind", "total_elapsed", "run_id",
        "verifier_description", "verifier_key", "live_article_count", "user_source_chunk_count",
        "live_search_warning",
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
    """Only show links to HTTPS Wikipedia pages from trusted Wikimedia hosts."""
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


STATUS_META = {
    Status.SUPPORTED: {"label": "SUPPORTED", "color": "#526B78", "icon": "✓"},
    Status.CONTRADICTED: {"label": "CONTRADICTED", "color": "#B0524C", "icon": "×"},
    Status.NOT_FOUND: {"label": "NOT FOUND IN SOURCES", "color": "#9B7047", "icon": "?"},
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


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_live_wikipedia_chunks(query: str):
    """Cache live source chunks for one hour to avoid repeated API calls."""
    return fetch_live_wikipedia_chunks(query)


def make_evidence_index(
    pipe, query: str, use_live_search: bool, user_source_text: str = ""
):
    """Add live and user-provided evidence for this run without changing FAISS on disk."""
    user_chunks = make_user_source_chunks(
        user_source_text, max_chars=MAX_USER_SOURCE_CHARS
    )
    live_chunks = []
    warning = None
    if use_live_search:
        try:
            live_chunks = cached_live_wikipedia_chunks(query)
            if not live_chunks:
                warning = "No matching live Wikipedia pages were returned for this query."
        except Exception as exc:
            logger.warning("Live Wikipedia search failed: %s", exc)
            warning = str(exc)[:350]

    additional_chunks = [*live_chunks, *user_chunks]
    if not additional_chunks:
        return pipe.index, [], [], warning
    try:
        augmented = AugmentedSearchIndex(pipe.index, additional_chunks)
    except Exception as exc:
        logger.exception("Could not add extra evidence to the search index.")
        return pipe.index, [], [], str(exc)[:350]
    return augmented, live_chunks, user_chunks, warning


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


# Calculate before rendering submit buttons below.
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
                        st.caption("Decision evidence: this passage produced the strongest entailment score.")
                    elif verdict.status is Status.CONTRADICTED:
                        st.warning("Decision evidence: this passage produced the strongest contradiction score.")
                    elif verdict.note:
                        st.caption(f"Verification check withheld a verdict: {verdict.note}")
                    else:
                        st.caption("Best available candidate: its entailment score is still below the support threshold.")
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


has_llm = settings.llm_backend != "groq" or bool(os.getenv("GROQ_API_KEY"))


def safe_markdown(text: str) -> str:
    """Stop model or source text loading remote images, turning prices into maths, or injecting HTML."""
    escaped = html.escape(text)
    # Prevent markdown images: ![...](...) -> [...](...)
    escaped = escaped.replace("![", "[")
    # Prevent LaTeX math: $...$ -> \$...$
    escaped = escaped.replace("$", "\\$")
    return escaped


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
            "CNN Verification: the same source-based RAG answer checked with TextCNN only. "
            "Unguarded baseline: a direct answer with no evidence check. "
            "Guarded RAG + CNN: one RAG answer checked by both DeBERTa and TextCNN. The headline score is 50% of the RAG/DeBERTa support rate plus 50% of the TextCNN support rate."
        ),
        on_change=clear_verification_state,
    )
    st.caption(
        "Guarded RAG, CNN Verification and Guarded RAG + CNN use the same source-grounded "
        "answer path. Only the verifier changes, so the 50/50 component rates are comparable."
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
    use_live_wikipedia = st.toggle(
        "Search live Wikipedia", value=True,
        help="Looks up a few relevant English Wikipedia pages for each question, alongside the saved project corpus.",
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
    if verifier_key in {"textcnn", "ensemble"}:
        if cnn_ready and verifier_key == "textcnn":
            st.caption("Selected verifier: TextCNN only")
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
            d_weight, c_weight = 0.5, 0.5
            st.caption("Selected verifier: 50% DeBERTa + 50% TextCNN")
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
        st.caption("Selected verifier: DeBERTa NLI only")
    else:
        st.caption("Verification is disabled in the unguarded baseline.")
    st.caption(
        "Guarded RAG + CNN always uses a fixed 50/50 split: half of the RAG/DeBERTa support rate "
        "plus half of the TextCNN support rate on the same RAG-generated answer. This is an experimental score, not calibrated accuracy."
    )
    st.caption("Evidence: saved corpus + live English Wikipedia + optional pasted source text")
    st.caption("Designed for CPU inference")

# Page header
if not has_llm:
    st.info(
        "No Groq key found. Checking pasted answers still works (claims are split by sentence). "
        "Questions are answered by quoting the sources. Add GROQ_API_KEY in Secrets for written answers."
    )
st.markdown(
    "<div class='satyameter-hero'>"
    "<div class='satyameter-mark'>EVIDENCE-FIRST AI</div>"
    "<h1 class='satyameter-title'>Satyameter</h1>"
    "<div class='satyameter-tagline'>Trust and verification layer</div>"
    "<div class='satyameter-subtitle'>Ask a question or paste an answer. Check each factual claim against retrieved evidence.</div>"
    "</div>",
    unsafe_allow_html=True,
)

# Keep the question workflow open-ended. Examples are optional shortcuts, not a whitelist.
ask_tab, verify_tab = st.tabs(["Ask a question", "Check an existing answer"])
ask_clicked = False
verify_clicked = False
ask_question = ""
ask_source_text = ""
check_question = ""
check_answer = ""
check_source_text = ""

with ask_tab:
    ask_left, ask_right = st.columns([1.75, 1])
    with ask_left:
        st.markdown("### Ask anything factual")
        if "question_input" not in st.session_state:
            st.session_state["question_input"] = ""
        st.selectbox(
            "Optional examples",
            ["Choose an example…"] + EXAMPLES,
            label_visibility="collapsed",
            key="example_choice",
            on_change=sync_example_question,
        )
        ask_question = st.text_area(
            "Your question",
            key="question_input",
            placeholder="Ask any factual question — it does not need to be in the examples above.",
            height=118,
            max_chars=settings.max_question_chars,
            label_visibility="collapsed",
            on_change=clear_verification_state,
        )
        st.caption(f"{len(ask_question)}/{settings.max_question_chars} characters")
        with st.expander("Add your own source material (optional)"):
            ask_source_text = st.text_area(
                "Reference text", key="ask_source_input",
                placeholder="Paste useful paragraphs, class notes, a report excerpt or source text. Satyameter will treat it as evidence for this run.",
                height=125, max_chars=MAX_USER_SOURCE_CHARS,
                label_visibility="collapsed", on_change=clear_verification_state,
            )
            st.caption(f"{len(ask_source_text)}/{MAX_USER_SOURCE_CHARS:,} source characters")
        ask_clicked = st.button(
            "Generate answer and verify",
            type="primary",
            width="stretch",
            key="ask_and_verify_button",
            disabled=(
                not bool(ask_question.strip())
                or (verifier_key in {"textcnn", "ensemble"} and not cnn_ready)
            ),
        )
    with ask_right:
        st.markdown("### How it works")
        st.markdown(
            "<div class='satyameter-panel-note'>"
            "01 &nbsp; Search the saved corpus and live Wikipedia<br>"
            "02 &nbsp; Generate an evidence-based answer<br>"
            "03 &nbsp; Split the answer into factual claims<br>"
            "04 &nbsp; Check claims with DeBERTa, TextCNN or both<br>"
            "05 &nbsp; Open the passages behind each decision"
            "</div>",
            unsafe_allow_html=True,
        )
        st.caption("The example list is only a starting point. You can enter your own topic or question.")

with verify_tab:
    verify_left, verify_right = st.columns([1.2, 1])
    with verify_left:
        st.markdown("### Paste the answer you want checked")
        check_question = st.text_area(
            "Question",
            key="check_question_input",
            placeholder="What question is this answer supposed to answer?",
            height=84,
            max_chars=settings.max_question_chars,
            on_change=clear_verification_state,
        )
        check_answer = st.text_area(
            "Answer to verify",
            key="answer_to_check_input",
            placeholder="Paste an answer from ChatGPT, a website, an assignment, or another source…",
            height=170,
            max_chars=12000,
            on_change=clear_verification_state,
        )
        st.caption(f"{len(check_answer)}/12,000 answer characters")
        with st.expander("Add your own source material (optional)"):
            check_source_text = st.text_area(
                "Reference text", key="check_source_input",
                placeholder="Paste supporting source text when the live or bundled sources do not cover the topic.",
                height=125, max_chars=MAX_USER_SOURCE_CHARS,
                label_visibility="collapsed", on_change=clear_verification_state,
            )
            st.caption(f"{len(check_source_text)}/{MAX_USER_SOURCE_CHARS:,} source characters")
        verify_clicked = st.button(
            "Verify this answer",
            type="primary",
            width="stretch",
            key="verify_existing_answer_button",
            disabled=(
                not bool(check_question.strip() and check_answer.strip())
                or not run_verification
                or (verifier_key in {"textcnn", "ensemble"} and not cnn_ready)
            ),
        )
    with verify_right:
        st.markdown("### What gets checked")
        st.markdown(
            "<div class='satyameter-panel-note'>"
            "Satyameter extracts separate factual claims from the text you paste. It then searches for evidence and checks each claim. "
            "It does not rewrite your answer before checking it."
            "</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "Choose Guarded RAG, CNN Verification, or Guarded RAG + CNN in the sidebar. "
            "The unguarded baseline intentionally does not verify claims."
        )

request_kind = None
request_question = ""
request_answer = ""
if ask_clicked:
    request_kind = "generated"
    request_question = ask_question.strip()
    request_source_text = ask_source_text.strip()
elif verify_clicked:
    request_kind = "provided"
    request_question = check_question.strip()
    request_answer = check_answer.strip()
    request_source_text = check_source_text.strip()
else:
    request_source_text = ""

if verify_clicked and not run_verification:
    st.warning("The unguarded baseline does not run verification. Select Guarded RAG, CNN Verification, or Guarded RAG + CNN in the sidebar.")
    request_kind = None

if request_kind:
    if len(request_question) > settings.max_question_chars:
        st.error(f"Keep the question under {settings.max_question_chars} characters.")
    else:
        try:
            with st.spinner("Searching evidence and checking the answer…"):
                started = time.perf_counter()
                pipe = load_pipeline()
                active_index, live_chunks, user_chunks, live_warning = make_evidence_index(
                    pipe, request_question, use_live_wikipedia, request_source_text
                )
                if request_kind == "provided":
                    answer, verification = pipe.verify_provided_answer(
                        request_question,
                        request_answer,
                        thresholds=thresholds,
                        verifier_model=verifier_key or "deberta",
                        index=active_index,
                    )
                else:
                    answer, verification = pipe.ask(
                        request_question,
                        guarded=rag_generation_mode,
                        rewrite=rewrite_enabled,
                        verifier_model=verifier_key or "deberta",
                        run_verification=run_verification,
                        thresholds=thresholds,
                        index=active_index,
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
            st.session_state["input_kind"] = request_kind
            st.session_state["total_elapsed"] = total_elapsed
            st.session_state["run_id"] = run_id
            st.session_state.setdefault("my_run_ids", []).append(run_id)
            st.session_state["verifier_description"] = verifier_label
            st.session_state["verifier_key"] = verifier_key
            st.session_state["live_article_count"] = len({chunk.doc_title for chunk in live_chunks})
            st.session_state["user_source_chunk_count"] = len(user_chunks)
            st.session_state["live_search_warning"] = live_warning
        except ValueError as exc:
            st.warning(str(exc))
        except FileNotFoundError as exc:
            logger.exception("A required Satyameter project file is missing.")
            st.error("A required project file is missing.")
            st.caption("Check that the bundled data/index and models folders are present. Rebuild the index only if it is incomplete.")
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
    input_kind = st.session_state.get("input_kind", "generated")

    st.divider()
    st.markdown("### Answer being checked" if input_kind == "provided" else "### Generated answer")
    if answer.rewritten_query:
        with st.expander("Inspect prompt rewriting"):
            st.caption("Original question")
            st.write(answer.question)
            st.caption("Rewritten retrieval query")
            st.caption(answer.rewritten_query)
    with st.container(border=True):
        if input_kind == "provided":
            st.text(answer.answer)
        else:
            st.markdown(safe_markdown(answer.answer or "(The language model returned an empty answer.)"))
    for notice in [*answer.notices, *(original.notices if original else ())]:
        st.warning(notice)

    live_count = st.session_state.get("live_article_count", 0)
    user_source_count = st.session_state.get("user_source_chunk_count", 0)
    live_warning = st.session_state.get("live_search_warning")
    if live_count or user_source_count:
        scope_parts = ["bundled corpus"]
        if live_count:
            scope_parts.append(f"{live_count} live Wikipedia article(s)")
        if user_source_count:
            scope_parts.append(f"your source text ({user_source_count} passage(s))")
        st.caption("Evidence scope: " + " + ".join(scope_parts) + ".")
    if user_source_count:
        st.caption("Your pasted source text was used as evidence for this run. Satyameter does not independently authenticate that material.")
    if use_live_wikipedia and live_warning:
        st.warning(
            "Live Wikipedia search did not add current articles for this run. "
            "Satyameter used the bundled collection and any source text you supplied."
        )
        with st.expander("Live search details"):
            st.code(live_warning)

    if original is None:
        st.caption(
            "Unguarded baseline: no claim extraction, evidence retrieval or verification was run. "
            "This result is the direct LLM output."
        )
    else:
        result = rethreshold(original, thresholds)
        st.markdown("### Verification overview")
        code, message = overall_verdict(result)
        banner = {"SUPPORTED": st.success, "CONFLICTS_WITH_SOURCES": st.error,
                  "PARTLY_SUPPORTED": st.warning}.get(code, st.info)
        banner(f"**{code.replace('_', ' ').title()}.** {message}")
        total_claims = len(result.verdicts)
        supported_count = sum(v.status is Status.SUPPORTED for v in result.verdicts)
        contradicted_count = sum(v.status is Status.CONTRADICTED for v in result.verdicts)
        decidable_count = supported_count + contradicted_count
        if result.is_ensemble:
            score_cols = st.columns(3)
            score_cols[0].metric("Combined 50/50 score", percent(result.faithfulness))
            score_cols[1].metric("RAG / DeBERTa support", percent(result.deberta_support_rate))
            score_cols[2].metric("TextCNN support", percent(result.textcnn_support_rate))
            detail_cols = st.columns(3)
            detail_cols[0].metric(
                "Contradicted claims",
                percent(result.contradiction_rate),
                f"{contradicted_count} of {total_claims}" if total_claims else None,
                delta_color="off",
            )
            detail_cols[1].metric(
                "Decidable claims",
                percent(result.coverage),
                f"{decidable_count} of {total_claims}" if total_claims else None,
                delta_color="off",
            )
            detail_cols[2].metric("Total claims", total_claims)
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Evidence-grounded support rate",
                percent(result.faithfulness),
                f"{supported_count} of {total_claims}" if total_claims else None,
                delta_color="off",
            )
            m2.metric(
                "Contradicted claims",
                percent(result.contradiction_rate),
                f"{contradicted_count} of {total_claims}" if total_claims else None,
                delta_color="off",
            )
            m3.metric(
                "Decidable claims",
                percent(result.coverage),
                f"{decidable_count} of {total_claims}" if total_claims else None,
                delta_color="off",
            )
            m4.metric("Total claims", total_claims)

        if result.faithfulness is not None:
            score_text = (
                "50% RAG / DeBERTa support rate + 50% TextCNN support rate"
                if result.is_ensemble
                else "Share of answer claims supported by retrieved evidence"
            )
            st.progress(max(0.0, min(1.0, float(result.faithfulness))), text=score_text)
            if (
                result.is_ensemble
                and result.deberta_support_rate is not None
                and result.textcnn_support_rate is not None
            ):
                st.caption(
                    f"({result.deberta_support_rate:.1%} × 50%) + "
                    f"({result.textcnn_support_rate:.1%} × 50%) = {result.faithfulness:.1%}. "
                    "Both model rates are measured on the same RAG-generated answer. Claim labels are decided separately using the 50/50 average of both models' NLI probabilities."
                )

        st.markdown("### Claim-level assessment")
        if not result.verdicts:
            st.caption("No assessable factual claims were extracted. Check that the answer contains factual statements, or try a shorter answer.")
        else:
            for verdict in result.verdicts:
                with st.container(border=True):
                    render_verdict(
                        verdict, st.session_state.get("verifier_description", "Selected verifier")
                    )
                    if verdict.note:
                        st.caption(f"Verdict check: {verdict.note}")
                    if verdict.status is Status.NOT_FOUND:
                        st.caption(
                            "The retrieved sources did not provide enough evidence for this claim. "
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
    else:
        st.caption("No question-level passages were supplied. Claim-level search results, when available, appear inside each assessment.")

    verification_label = st.session_state.get("verifier_description") or "Not run"
    st.caption(
        f"Mode: {st.session_state.get('mode', '—')}  ·  "
        f"Input: {'pasted answer' if input_kind == 'provided' else 'question'}  ·  "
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
            "evidence-grounded support—not a guarantee of truth."
        )

# Local run history
with st.expander("Your runs in this session"):
    try:
        mine = set(st.session_state.get("my_run_ids", []))
        history = [
            row for row in SQLiteStore(settings.history_path).recent_runs(100)
            if row["run_id"] in mine
        ][:10]
        if history:
            st.caption(
                "Only runs from this browser session are shown, so other visitors cannot see your questions."
            )
            for row in history:
                with st.container(border=True):
                    run_left, run_middle, run_right = st.columns([1.0, 3.6, 1.2])
                    with run_left:
                        st.markdown(f"**Run #{row['run_id']}**")
                        st.caption(format_ist_timestamp(row["created_at"]))
                    with run_middle:
                        st.markdown(f"**{html.escape(row['question'])}**")
                        st.caption(
                            f"{row['mode']} · {row.get('model') or 'Unknown generation model'}"
                        )
                        verifier = row.get("verifier_model") or (
                            "No verification (baseline)"
                            if row.get("mode") == "Unguarded baseline"
                            else "Not recorded (older run)"
                        )
                        st.caption(verifier)
                    with run_right:
                        if row.get("mode") == "Guarded RAG + CNN":
                            score_title = (
                                "Weighted score"
                                if row.get("support_score_method") == "weighted_component_support_rate"
                                else "Older score" if row.get("faithfulness") is not None
                                else "Weighted score"
                            )
                        else:
                            score_title = "Evidence score"
                        st.metric(score_title, percent(row.get("faithfulness")))
                        if row.get("mode") == "Guarded RAG + CNN" and score_title == "Older score":
                            st.caption("Saved before the weighted-rate calculation; component rates were not stored.")
                    detail_left, detail_middle, detail_right = st.columns(3)
                    with detail_left:
                        st.caption(
                            f"Claims assessed: {row.get('claim_count', 0) if row.get('verifier_model') else '—'}"
                        )
                    with detail_middle:
                        if row.get("mode") == "Guarded RAG + CNN":
                            d_weight = row.get("ensemble_deberta_weight")
                            c_weight = row.get("ensemble_textcnn_weight")
                            weight_label = (
                                f"{d_weight:.0%}/{c_weight:.0%}"
                                if d_weight is not None and c_weight is not None
                                else "not recorded"
                            )
                            st.caption(
                                f"DeBERTa {percent(row.get('deberta_support_rate'))} · "
                                f"TextCNN {percent(row.get('textcnn_support_rate'))} · "
                                f"Weights {weight_label}"
                            )
                        else:
                            st.caption(
                                f"Support threshold: {row['support_threshold']:.2f}"
                                if row.get("support_threshold") is not None
                                else "Support threshold: —"
                            )
                    with detail_right:
                        elapsed = row.get("total_elapsed_s")
                        st.caption(f"Runtime: {elapsed:.1f}s" if elapsed is not None else "Runtime: —")
        else:
            st.caption(
                "Completed runs appear here. On Streamlit Community Cloud, local history "
                "may reset when the app restarts or is redeployed."
            )
    except Exception as exc:
        logger.exception("Could not read the local run history.")
        st.warning("Recent run history could not be loaded. Your saved SQLite data has not been deleted.")
        with st.expander("History error details"):
            st.code(str(exc)[:800])

with st.expander("About this project and its limits"):
    st.write(
        "Satyameter accepts open-ended questions and pasted answers. It searches the bundled English "
        "Wikipedia collection and can fetch a small set of live English Wikipedia pages. You can also "
        "paste your own reference text for a one-run evidence source. It does not search the whole web, "
        "and neither Wikipedia nor supplied text is guaranteed to be complete or correct. A claim "
        "marked Not Found may still be true; the supplied passages may simply not say enough."
    )
    st.write(
        "The combined mode calculates (RAG / DeBERTa support rate × 50%) + (TextCNN support rate × 50%). "
        "For example, 100% and 50% produce 75%. This is an evidence-support score, not a calibrated "
        "accuracy figure or proof that combining the models improves accuracy."
    )

st.divider()
st.caption(
    "Satyameter is an academic project. Review the cited passages before relying on an important claim. "
    "The local history database may be cleared by a Streamlit Cloud restart or redeployment."
)
from datetime import datetime
current_year = datetime.now().year
footer_html = (
    f"<div style='text-align: center; padding: 1rem; color: var(--st-text-color); "
    f"background: var(--st-secondary-background-color); border-radius: 10px; margin-top: 1rem;'>"
    f"© {current_year} Priyanshu Singh. All rights reserved.</div>"
)
st.markdown(footer_html, unsafe_allow_html=True)
