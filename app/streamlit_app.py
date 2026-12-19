"""Satyameter web dashboard. Run with: python -m streamlit run app/streamlit_app.py"""

from __future__ import annotations

import html
import json
import logging
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(
    page_title="Satyameter | Evidence-first AI",
    page_icon=":material/fact_check:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Streamlit Cloud secrets must reach os.environ before Settings() reads them.
SECRET_KEYS = (
    "GROQ_API_KEY", "GROQ_MODEL", "GROQ_REASONING_EFFORT", "LLM_BACKEND",
    "OLLAMA_BASE_URL", "OLLAMA_MODEL", "CPU_THREADS", "ENSEMBLE_DEBERTA_WEIGHT",
    "ENSEMBLE_TEXTCNN_WEIGHT", "MAX_QUESTION_CHARS",
)
try:
    for _key in SECRET_KEYS:
        if _key in st.secrets:
            os.environ.setdefault(_key, str(st.secrets[_key]))
except Exception:
    pass

from satyameter.config import get_settings
from satyameter.modes import MODE_CONFIGS, SHARED_THRESHOLDS, get_mode_config
from satyameter.storage import SQLiteStore, format_ist_timestamp
from satyameter.verification.textcnn import TextCNN
from satyameter.verification.verifier import (
    Status, Thresholds, is_negated, order_evidence_for_display, rethreshold,
)

settings = get_settings()
logger = logging.getLogger(__name__)
MAX_SESSION_RUNS_PER_HOUR = 10
SESSION_WINDOW_SECONDS = 60 * 60

PALETTES = {
    "light": {"accent": "#4054B2", "danger": "#C53030", "muted": "#8A90A0", "track": "rgba(27,31,42,.08)"},
    "dark": {"accent": "#8496EE", "danger": "#F07070", "muted": "#6E7587", "track": "rgba(230,232,238,.10)"},
}


def current_palette() -> dict:
    try:
        theme_type = st.context.theme.type or "light"
    except Exception:
        theme_type = "light"
    return PALETTES.get(theme_type, PALETTES["light"])


PALETTE = current_palette()

st.markdown(
    f"""
    <style>
    .block-container {{padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1240px;}}
    h1, h2, h3 {{letter-spacing: -.02em;}}
    [data-testid="stMetric"] {{
        border: 1px solid rgba(128,128,128,.22);
        border-radius: .75rem;
        padding: .9rem 1rem;
    }}
    [data-testid="stMetricLabel"] p {{font-size: .8rem; opacity: .75;}}
    [data-testid="stMetricValue"] {{font-size: 1.6rem; font-weight: 600;}}
    div.stButton > button[kind="primary"] {{min-height: 2.9rem; font-weight: 600;}}
    @keyframes sm-rise {{from {{opacity: 0; transform: translateY(6px);}} to {{opacity: 1; transform: none;}}}}
    .sm-hero {{animation: sm-rise .45s ease-out both; padding: .25rem 0 1.25rem;}}
    .sm-eyebrow {{
        color: {PALETTE['accent']}; font-size: .72rem; font-weight: 700;
        letter-spacing: .16em; text-transform: uppercase; margin-bottom: .4rem;
    }}
    .sm-title {{font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: 0 0 .5rem;}}
    .sm-subtitle {{opacity: .72; font-size: 1.02rem; line-height: 1.55; max-width: 44rem;}}
    .sm-steps {{list-style: none; padding: 0; margin: .25rem 0 0;}}
    .sm-steps li {{
        display: flex; gap: .7rem; align-items: flex-start; padding: .42rem 0;
        font-size: .9rem; line-height: 1.4; animation: sm-rise .35s ease-out both;
    }}
    .sm-step-dot {{
        flex: none; width: 1.45rem; height: 1.45rem; border-radius: 999px;
        display: inline-flex; align-items: center; justify-content: center;
        font-size: .72rem; font-weight: 700; color: {PALETTE['accent']};
        border: 1.5px solid {PALETTE['accent']};
    }}
    .sm-meter {{animation: sm-rise .4s ease-out both;}}
    .sm-meter-score {{font-size: 3rem; font-weight: 700; line-height: 1; color: {PALETTE['accent']};}}
    .sm-meter-caption {{opacity: .7; font-size: .88rem; margin-top: .35rem;}}
    .sm-bar {{display: flex; height: .7rem; border-radius: 999px; overflow: hidden;
              background: {PALETTE['track']}; margin: 1rem 0 .6rem; gap: 2px;}}
    .sm-bar span {{display: block; height: 100%; transition: width .6s ease;}}
    .sm-legend {{display: flex; flex-wrap: wrap; gap: 1.1rem; font-size: .82rem; opacity: .85;}}
    .sm-legend i {{display: inline-block; width: .6rem; height: .6rem; border-radius: 999px;
                   margin-right: .4rem; vertical-align: middle;}}
    .sm-badge {{
        display: inline-flex; align-items: center; gap: .3rem; padding: .18rem .55rem;
        border-radius: 999px; font-size: .7rem; font-weight: 700; letter-spacing: .05em;
        text-transform: uppercase; white-space: nowrap;
    }}
    .sm-claim {{display: flex; gap: .75rem; align-items: flex-start; flex-wrap: wrap;}}
    .sm-claim-text {{font-weight: 500; font-size: .98rem; line-height: 1.5; flex: 1 1 16rem;}}
    .sm-scores {{display: grid; grid-template-columns: auto 1fr auto; gap: .3rem .6rem;
                 align-items: center; font-size: .78rem; margin: .35rem 0 .5rem; max-width: 26rem;}}
    .sm-scores .track {{height: .35rem; border-radius: 999px; background: {PALETTE['track']}; overflow: hidden;}}
    .sm-scores .fill {{height: 100%; border-radius: 999px;}}
    </style>
    """,
    unsafe_allow_html=True,
)

STATUS_META = {
    Status.SUPPORTED: {"label": "Supported", "color": PALETTE["accent"], "icon": "✓"},
    Status.CONTRADICTED: {"label": "Contradicted", "color": PALETTE["danger"], "icon": "✕"},
    Status.NOT_FOUND: {"label": "Not found", "color": PALETTE["muted"], "icon": "?"},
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
MODE_CAPTIONS = {
    "Guarded RAG": "Source-grounded answer · DeBERTa check",
    "CNN Verification": "Direct answer · TextCNN check",
    "Unguarded baseline": "Direct answer · no checks",
    "Guarded RAG + CNN": "Source-grounded · DeBERTa + TextCNN",
}
MODE_STEPS = {
    "Guarded RAG": [
        "Rewrite the query", "Retrieve Wikipedia passages", "Generate a grounded answer",
        "Extract atomic claims", "Retrieve evidence per claim", "Verify with DeBERTa NLI",
    ],
    "CNN Verification": [
        "Direct LLM answer (no context)", "Extract atomic claims",
        "Retrieve evidence per claim", "Verify with TextCNN",
    ],
    "Unguarded baseline": ["Direct LLM answer", "No retrieval or verification"],
    "Guarded RAG + CNN": [
        "Rewrite the query", "Retrieve Wikipedia passages", "Generate a grounded answer",
        "Extract atomic claims", "Retrieve evidence per claim",
        "Blend DeBERTa + TextCNN scores", "Apply shared thresholds",
    ],
}
THRESHOLD_KEYS = {
    "shared_support_threshold": SHARED_THRESHOLDS["entail"],
    "shared_contradiction_threshold": SHARED_THRESHOLDS["contradict"],
    "shared_entailment_ceiling": SHARED_THRESHOLDS["entail_ceiling"],
}


# --- State helpers ---------------------------------------------------------

def clear_verification_state() -> None:
    """Prevent a previous result from appearing under a newly edited request."""
    for key in (
        "answer", "verification", "mode", "total_elapsed", "run_id",
        "verifier_description", "verifier_key",
    ):
        st.session_state.pop(key, None)


def sync_example_question() -> None:
    """Copy a selected sample into the question box and clear stale results."""
    selected = st.session_state.get("example_choice")
    if selected:
        st.session_state["question_input"] = selected
    clear_verification_state()


def reset_thresholds() -> None:
    for key, value in THRESHOLD_KEYS.items():
        st.session_state[key] = value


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


# --- Formatting helpers ----------------------------------------------------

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


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def plain_markdown(text: str) -> str:
    """Escape characters that Streamlit Markdown would turn into LaTeX or HTML."""
    return html.escape(text or "").replace("$", "\\$")


def badge_html(status: Status) -> str:
    meta = STATUS_META[status]
    return (
        f"<span class='sm-badge' style='background:{meta['color']}1f;color:{meta['color']};"
        f"border:1px solid {meta['color']}55'>{meta['icon']} {meta['label']}</span>"
    )


def score_bars_html(scores) -> str:
    rows = []
    for label, value, color in (
        ("Entail", scores.entailment, PALETTE["accent"]),
        ("Contra", scores.contradiction, PALETTE["danger"]),
        ("Neutral", scores.neutral, PALETTE["muted"]),
    ):
        width = max(0.0, min(1.0, float(value))) * 100
        rows.append(
            f"<span>{label}</span><div class='track'><div class='fill' "
            f"style='width:{width:.1f}%;background:{color}'></div></div><span>{value:.3f}</span>"
        )
    return "<div class='sm-scores'>" + "".join(rows) + "</div>"


# --- Cached resources ------------------------------------------------------

@st.cache_resource
def get_textcnn_probe():
    return TextCNN(settings.textcnn_checkpoint, settings.textcnn_vocab, cpu_threads=settings.cpu_threads)


@st.cache_resource(show_spinner="Loading the retrieval, language and verification models…")
def load_pipeline():
    from satyameter.pipeline import Satyameter

    # Share the checkpoint probe with the pipeline to avoid loading the
    # TextCNN checkpoint payload twice on low-memory machines.
    return Satyameter(textcnn=get_textcnn_probe())


@st.cache_data
def load_saved_nli_benchmark() -> dict:
    """Load the most recently saved standalone MNLI comparison, if present."""
    benchmark_path = settings.root / "models" / "nli_comparison.json"
    if not benchmark_path.is_file():
        return {}
    try:
        payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", {})
        return metrics if isinstance(metrics, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def llm_key_missing() -> bool:
    if settings.llm_backend != "groq":
        return False
    key = os.getenv("GROQ_API_KEY", "").strip()
    return not key or key == "your_groq_api_key_here"


# --- Rendering -------------------------------------------------------------

def render_meter(result, verifier_key: str | None) -> None:
    counts = {status: 0 for status in Status}
    for verdict in result.verdicts:
        counts[verdict.status] += 1
    total = max(1, len(result.verdicts))
    segments = "".join(
        f"<span style='width:{counts[s] / total * 100:.2f}%;background:{STATUS_META[s]['color']}'></span>"
        for s in (Status.SUPPORTED, Status.CONTRADICTED, Status.NOT_FOUND) if counts[s]
    )
    legend = "".join(
        f"<span><i style='background:{STATUS_META[s]['color']}'></i>{STATUS_META[s]['label']} · {counts[s]}</span>"
        for s in (Status.SUPPORTED, Status.CONTRADICTED, Status.NOT_FOUND)
    )
    caption = (
        f"{result.ensemble_deberta_weight:.0%} DeBERTa + {result.ensemble_textcnn_weight:.0%} TextCNN support rate"
        if verifier_key == "ensemble" else "of answer claims are supported by retrieved evidence"
    )
    st.markdown(
        "<div class='sm-meter'>"
        f"<div class='sm-meter-score'>{percent(result.faithfulness)}</div>"
        f"<div class='sm-meter-caption'>{html.escape(caption)}</div>"
        f"<div class='sm-bar' role='img' aria-label='Claim distribution'>{segments}</div>"
        f"<div class='sm-legend'>{legend}</div></div>",
        unsafe_allow_html=True,
    )


def render_evidence(verdict, verifier_label: str) -> None:
    ordered_evidence = order_evidence_for_display(verdict)
    for number, evidence in enumerate(ordered_evidence, start=1):
        chunk, scores = evidence.chunk, evidence.scores
        if evidence is verdict.best:
            if verdict.status is Status.SUPPORTED:
                st.info("Decision evidence — strongest entailment score.", icon=":material/verified:")
            elif verdict.status is Status.CONTRADICTED:
                st.warning("Decision evidence — strongest contradiction score.", icon=":material/report:")
            else:
                st.caption("Best available candidate — entailment is still below the support threshold.")
        source_url = safe_source_url(chunk.url)
        heading = f"**{number}. {plain_markdown(chunk.doc_title)} — {plain_markdown(chunk.section)}**"
        st.markdown(heading + (f" · [Open source]({source_url})" if source_url else ""))
        retrieval_label = {
            "claim": "Claim-level semantic retrieval (hybrid reranking)",
            "answer": "Question-level retrieved passage",
            "lexical": "Exact keyword/date retrieval",
        }.get(evidence.source, "Hybrid evidence retrieval")
        retrieval_bits = [retrieval_label]
        if evidence.retrieval_score is not None:
            retrieval_bits.append(f"hybrid {evidence.retrieval_score:.3f}")
        if evidence.lexical_score is not None:
            retrieval_bits.append(f"lexical {evidence.lexical_score:.3f}")
        st.caption(" · ".join(retrieval_bits) + f" · scored by {verifier_label}")
        st.markdown(score_bars_html(scores), unsafe_allow_html=True)
        if evidence.model_scores:
            st.caption("Individual models · " + " · ".join(
                f"{name}: E {s.entailment:.3f} / C {s.contradiction:.3f} / N {s.neutral:.3f}"
                for name, s in evidence.model_scores.items()
            ))
        st.markdown(plain_markdown(chunk.text))
        if evidence.context_chunks:
            st.caption("Adjacent same-section context included for date/event verification:")
            for context_chunk in evidence.context_chunks:
                st.markdown(
                    f"**{plain_markdown(context_chunk.doc_title)} — {plain_markdown(context_chunk.section)}**"
                )
                st.markdown(plain_markdown(context_chunk.text))
        if number != len(ordered_evidence):
            st.divider()


def render_verdict(verdict, verifier_label: str) -> None:
    with st.container(border=True):
        st.markdown(
            f"<div class='sm-claim'>{badge_html(verdict.status)}"
            f"<span class='sm-claim-text'>{html.escape(verdict.claim)}</span></div>",
            unsafe_allow_html=True,
        )
        if verdict.status is Status.CONTRADICTED and is_negated(verdict.claim):
            st.caption(
                "This claim contains a negation. NLI models can misread negative wording — "
                "inspect the evidence before treating it as a definite falsehood."
            )
        if verdict.status is Status.NOT_FOUND:
            st.caption("The knowledge base lacked enough evidence. That does not mean the claim is false.")
        if verdict.evidence:
            with st.expander(f"Inspect evidence · {len(verdict.evidence)} passages"):
                render_evidence(verdict, verifier_label)
        elif verdict.best is None:
            st.caption("No evidence passage was retrieved for this claim.")


def render_history() -> None:
    try:
        history = SQLiteStore(settings.history_path).recent_runs(10)
    except Exception as exc:
        logger.exception("Could not read the local run history.")
        st.warning("Recent run history could not be loaded. Your saved SQLite data has not been deleted.")
        st.code(str(exc)[:800])
        return
    if not history:
        st.caption(
            "Completed runs appear here. On Streamlit Community Cloud, local history "
            "may reset when the app restarts or is redeployed."
        )
        return
    for row in history:
        with st.container(border=True):
            left, right = st.columns([4, 1], vertical_alignment="center")
            with left:
                st.markdown(f"**{plain_markdown(row['question'])}**")
                verifier = row.get("verifier_model") or (
                    "No verification" if row.get("mode") == "Unguarded baseline" else "Verifier not recorded"
                )
                elapsed = row.get("total_elapsed_s")
                st.caption(
                    f"Run #{row['run_id']} · {format_ist_timestamp(row['created_at'])} · {row['mode']} · "
                    f"{verifier} · " + (f"{elapsed:.1f}s" if elapsed is not None else "—")
                    + (f" · {row.get('claim_count', 0)} claims" if row.get("verifier_model") else "")
                )
                if row.get("mode") == "Guarded RAG + CNN" and row.get("deberta_support_rate") is not None:
                    st.caption(
                        f"DeBERTa {percent(row.get('deberta_support_rate'))} · "
                        f"TextCNN {percent(row.get('textcnn_support_rate'))}"
                    )
            with right:
                st.metric("Evidence score", percent(row.get("faithfulness")))


# --- Sidebar ---------------------------------------------------------------

for _key, _value in THRESHOLD_KEYS.items():
    st.session_state.setdefault(_key, _value)

with st.sidebar:
    st.markdown("### :material/fact_check: Satyameter")
    st.caption("Evidence-first answer checking")

    answer_mode = st.radio(
        "System mode",
        list(MODE_CONFIGS),
        captions=[MODE_CAPTIONS[m] for m in MODE_CONFIGS],
        on_change=clear_verification_state,
        key="answer_mode",
    )
    mode_config = get_mode_config(answer_mode)
    rag_generation_mode = mode_config.guarded_generation
    run_verification = mode_config.verify_claims
    verifier_key = mode_config.verifier_model
    rewrite_enabled = st.toggle(
        "Prompt rewriting", value=True, disabled=not rag_generation_mode,
        help="Rewrites the retrieval query while preserving names, dates and constraints.",
        on_change=clear_verification_state,
    )

    with st.expander(":material/tune: Verification thresholds", expanded=False):
        entail = st.slider(
            "Support threshold", 0.30, 0.99, step=0.01,
            disabled=not run_verification, key="shared_support_threshold",
        )
        contradict = st.slider(
            "Contradiction threshold", 0.30, 0.999, step=0.01, format="%.3f",
            disabled=not run_verification, key="shared_contradiction_threshold",
        )
        ceiling = st.slider(
            "Max entailment for contradiction", 0.05, 0.50, step=0.05,
            disabled=not run_verification, key="shared_entailment_ceiling",
        )
        st.button(
            "Reset to defaults", on_click=reset_thresholds, width="stretch",
            disabled=not run_verification, icon=":material/restart_alt:",
        )
        st.caption(
            "Changes re-score the current claims instantly, without another model call."
            if run_verification else "Inactive — the unguarded baseline performs no verification."
        )
    thresholds = Thresholds(entail=entail, contradict=contradict, entail_ceiling=ceiling)

    cnn_probe = get_textcnn_probe()
    cnn_ready = cnn_probe.available
    ensemble_weights_valid = True
    if verifier_key == "ensemble":
        try:
            settings.normalized_ensemble_weights
        except ValueError:
            ensemble_weights_valid = False

    with st.expander(":material/memory: Runtime", expanded=False):
        st.caption(f"LLM backend · `{settings.llm_backend}`")
        st.caption(f"Embeddings · `{settings.embed_model}`")
        st.caption(f"DeBERTa NLI · `{settings.nli_model}`")
        st.caption(
            "TextCNN · checkpoint ready" if cnn_ready
            else f"TextCNN · unavailable — {cnn_probe.compatibility_message}"
        )
        if verifier_key in {"textcnn", "ensemble"}:
            cnn_metric = load_saved_nli_benchmark().get("TextCNN (standalone)", {})
            if cnn_metric.get("accuracy") is not None:
                st.caption(
                    f"TextCNN MNLI benchmark: {cnn_metric['accuracy']:.1%} accuracy / "
                    f"{cnn_metric.get('macro_f1', 0.0):.1%} macro F1. A general benchmark, "
                    "not Satyameter-domain accuracy — treat CNN verdicts as experimental."
                )
        if verifier_key == "ensemble" and ensemble_weights_valid:
            d_weight, c_weight = settings.normalized_ensemble_weights
            st.caption(f"Ensemble weights · {d_weight:.0%} DeBERTa / {c_weight:.0%} TextCNN")

    used_requests = len(recent_session_requests())
    st.progress(
        min(1.0, used_requests / MAX_SESSION_RUNS_PER_HOUR),
        text=f"{used_requests}/{MAX_SESSION_RUNS_PER_HOUR} runs this hour",
    )
    st.caption("A light per-session limit · CPU inference")

# --- Header & question -----------------------------------------------------

st.markdown(
    "<div class='sm-hero'>"
    "<div class='sm-eyebrow'>Trust &amp; verification layer</div>"
    "<div class='sm-title'>Satyameter</div>"
    "<div class='sm-subtitle'>See what an AI answer claims, which passages support it, "
    "and what is still uncertain.</div>"
    "</div>",
    unsafe_allow_html=True,
)

if llm_key_missing():
    st.warning(
        "No Groq API key found. Add `GROQ_API_KEY` in **Settings → Secrets** on Streamlit Cloud "
        "or in your local `.env` file.",
        icon=":material/key:",
    )

st.session_state.setdefault("question_input", "")
left, right = st.columns([2.2, 1], gap="large")
with left:
    with st.container(border=True):
        st.markdown("##### Ask a factual question")
        question = st.text_area(
            "Your question",
            key="question_input",
            placeholder="e.g. Who discovered penicillin and when?",
            height=110,
            max_chars=settings.max_question_chars,
            label_visibility="collapsed",
            on_change=clear_verification_state,
        )
        st.pills(
            "Try an example", EXAMPLES, key="example_choice",
            on_change=sync_example_question,
        )

        session_requests = recent_session_requests()
        requests_remaining = MAX_SESSION_RUNS_PER_HOUR - len(session_requests)
        question_too_long = len(question.strip()) > settings.max_question_chars
        cnn_blocked = verifier_key in {"textcnn", "ensemble"} and not cnn_ready
        run_disabled = (
            not question.strip()
            or question_too_long
            or requests_remaining <= 0
            or cnn_blocked
            or (verifier_key == "ensemble" and not ensemble_weights_valid)
        )
        button_col, count_col = st.columns([3, 1], vertical_alignment="center")
        with button_col:
            run_clicked = st.button(
                "Run verification" if run_verification else "Generate answer",
                type="primary", disabled=run_disabled, width="stretch",
                icon=":material/play_arrow:",
            )
        with count_col:
            st.caption(f"{len(question)}/{settings.max_question_chars} characters")
        if requests_remaining <= 0:
            st.warning("This session reached its hourly run limit. Try again after the window resets.")
        if cnn_blocked:
            st.error("CNN modes need a compatible TextCNN checkpoint in the models folder.")
        if verifier_key == "ensemble" and not ensemble_weights_valid:
            st.error("At least one ensemble weight must be greater than zero. Update the settings and restart.")

with right:
    with st.container(border=True):
        st.markdown(f"##### {answer_mode}")
        steps = "".join(
            f"<li style='animation-delay:{i * 50}ms'><span class='sm-step-dot'>{i}</span>"
            f"<span>{html.escape(step)}</span></li>"
            for i, step in enumerate(MODE_STEPS[answer_mode], start=1)
        )
        st.markdown(f"<ol class='sm-steps'>{steps}</ol>", unsafe_allow_html=True)

# --- Run -------------------------------------------------------------------

if run_clicked:
    record_session_request()
    with st.status("Running Satyameter…", expanded=True) as run_status:
        try:
            started = time.perf_counter()
            st.write("Loading models (first run downloads weights)…")
            pipe = load_pipeline()
            st.write(
                "Retrieving evidence, generating the answer and checking each claim…"
                if run_verification else "Generating a direct answer…"
            )
            answer, verification = pipe.ask(
                question.strip(),
                guarded=rag_generation_mode,
                rewrite=rewrite_enabled,
                verifier_model=verifier_key or "deberta",
                run_verification=run_verification,
                thresholds=thresholds,
            )
            verifier_label = (
                pipe.get_verifier_description(verifier_key) if verifier_key is not None else None
            )
            total_elapsed = time.perf_counter() - started
            try:
                run_id = SQLiteStore(settings.history_path).save_run(
                    answer, verification, answer_mode, verifier_model=verifier_label,
                    thresholds=thresholds if run_verification else None,
                    total_elapsed_s=total_elapsed,
                )
            except Exception:
                logger.exception("Could not save the run history.")
                run_id = None
            st.session_state.update(
                answer=answer, verification=verification, mode=answer_mode,
                total_elapsed=total_elapsed, run_id=run_id,
                verifier_description=verifier_label, verifier_key=verifier_key,
            )
            run_status.update(label=f"Finished in {total_elapsed:.1f}s", state="complete", expanded=False)
            st.toast("Verification complete", icon=":material/check_circle:")
        except FileNotFoundError as exc:
            logger.exception("A required Satyameter project file is missing.")
            run_status.update(label="A required project file is missing", state="error")
            st.write("Check that the bundled `data/index` and `models` folders are present.")
            st.code(str(exc))
        except Exception as exc:
            logger.exception("Satyameter could not complete a request.")
            message = str(exc).lower()
            if "rate limit" in message or "ratelimit" in message:
                label = "The language-model service hit its rate limit — wait a little and retry"
            elif "api key" in message or "authentication" in message or "401" in message:
                label = "The Groq key is missing or was not accepted"
            else:
                label = "Satyameter could not complete this request"
            run_status.update(label=label, state="error")
            st.code(str(exc)[:1200])

# --- Results ---------------------------------------------------------------

if "answer" in st.session_state:
    answer = st.session_state["answer"]
    original = st.session_state.get("verification")
    shown_verifier_key = st.session_state.get("verifier_key")
    verifier_label = st.session_state.get("verifier_description") or "Selected verifier"

    st.space("medium")
    result = rethreshold(original, thresholds) if original is not None else None

    answer_col, meter_col = st.columns([2.2, 1], gap="large")
    with answer_col:
        with st.container(border=True):
            st.markdown("##### Generated answer")
            st.markdown(answer.answer or "_The language model returned an empty answer._")
            if answer.rewritten_query:
                with st.expander("Inspect prompt rewriting"):
                    st.caption("Original question")
                    st.markdown(plain_markdown(answer.question))
                    st.caption("Rewritten retrieval query")
                    st.markdown(plain_markdown(answer.rewritten_query))
    with meter_col:
        with st.container(border=True):
            st.markdown("##### Evidence score")
            if result is None:
                st.caption(
                    "Unguarded baseline — no claim extraction, retrieval or verification ran. "
                    "This is the raw LLM output."
                )
            else:
                render_meter(result, shown_verifier_key)
                if (
                    shown_verifier_key == "ensemble"
                    and result.deberta_support_rate is not None
                    and result.textcnn_support_rate is not None
                ):
                    st.caption(
                        f"DeBERTa {result.deberta_support_rate:.1%} × {result.ensemble_deberta_weight:.0%} + "
                        f"TextCNN {result.textcnn_support_rate:.1%} × {result.ensemble_textcnn_weight:.0%}"
                    )

    if result is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Total claims", len(result.verdicts))
        m2.metric("Contradicted", percent(result.contradiction_rate))
        m3.metric("Decidable", percent(result.coverage))

    claim_tab_label = f"Claims ({len(result.verdicts)})" if result is not None else "Claims"
    tabs = st.tabs([
        f":material/rule: {claim_tab_label}",
        f":material/menu_book: Sources ({len(answer.hits)})",
        ":material/info: Run details",
    ])

    with tabs[0]:
        if result is None:
            st.caption("Claims are not assessed in the unguarded baseline.")
        elif not result.verdicts:
            st.info(
                "No assessable factual claims were extracted. The answer may be empty or the "
                "knowledge base may not contain the requested information."
            )
        else:
            counts = {status: 0 for status in Status}
            for verdict in result.verdicts:
                counts[verdict.status] += 1
            filter_options = ["All"] + [STATUS_META[s]["label"] for s in Status if counts[s]]
            chosen = st.segmented_control(
                "Filter claims", filter_options, default="All",
                format_func=lambda label: (
                    f"{label} · {len(result.verdicts)}" if label == "All"
                    else f"{label} · {next(counts[s] for s in Status if STATUS_META[s]['label'] == label)}"
                ),
                key="claim_filter", label_visibility="collapsed",
            ) or "All"
            for verdict in result.verdicts:
                if chosen == "All" or STATUS_META[verdict.status]["label"] == chosen:
                    render_verdict(verdict, verifier_label)

    with tabs[1]:
        if answer.hits:
            for i, hit in enumerate(answer.hits, start=1):
                chunk = hit.chunk
                with st.expander(f"{i}. {chunk.doc_title} — {chunk.section} · similarity {hit.score:.3f}"):
                    st.markdown(plain_markdown(chunk.text))
                    source_url = safe_source_url(chunk.url)
                    if source_url:
                        st.markdown(f"[Open source article]({source_url})")
        elif original is not None and st.session_state.get("mode") == "CNN Verification":
            st.caption(
                "No question-level passages were used during generation. Evidence for each claim "
                "is retrieved separately and shown inside its claim card."
            )
        else:
            st.caption("No question-level retrieval was performed in this mode.")

    with tabs[2]:
        d1, d2 = st.columns(2)
        d1.metric("Total runtime", f"{st.session_state.get('total_elapsed', 0):.1f}s")
        d2.metric("Run ID", st.session_state.get("run_id") or "—")
        st.caption(f"Mode · {st.session_state.get('mode', '—')}")
        st.caption(f"Generation model · {answer.model}")
        st.caption(f"Verification model · {st.session_state.get('verifier_description') or 'Not run'}")
        if original is not None:
            st.caption(
                f"Thresholds · support {thresholds.entail:.2f} · contradiction {thresholds.contradict:.3f} "
                f"· entailment ceiling {thresholds.entail_ceiling:.2f}"
            )
            st.info(
                "Supported means a retrieved passage entails the claim. Contradicted means the model "
                "detected conflicting evidence. Not found means adequate support was not located — it "
                "does not prove the claim is false. The score measures evidence-grounded faithfulness, "
                "not a guarantee of truth.",
                icon=":material/lightbulb:",
            )

# --- Footer ----------------------------------------------------------------

st.space("large")
hist_col, about_col = st.columns(2, gap="medium")
with hist_col:
    with st.expander(":material/history: Recent local run history"):
        render_history()
with about_col:
    with st.expander(":material/help: About this project and its limits"):
        st.write(
            "Satyameter searches a curated, English-language Wikipedia collection. It does not search "
            "the whole web, and its knowledge base is not updated automatically. A claim marked "
            "Not found may still be true; the supplied passages may simply not say enough."
        )
        st.write(
            "The TextCNN benchmark is lower than the DeBERTa benchmark in the supplied MNLI comparison. "
            "The combined mode is kept as an experiment, not as proof that combining the models improves accuracy."
        )
st.caption(
    "Satyameter is an academic project. Check the cited passages before relying on an important claim."
)
