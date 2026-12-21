"""Run the same question set through all four independent Satyameter modes."""

from __future__ import annotations

import csv
from pathlib import Path

from satyameter.modes import (
    CNN_STARTING_THRESHOLDS, DEBERTA_STARTING_THRESHOLDS,
    ENSEMBLE_CNN_THRESHOLDS, ENSEMBLE_DEBERTA_THRESHOLDS,
)
from satyameter.verification.claims import extract_claims
from satyameter.verification.verifier import is_negated, Thresholds

FIELDS = [
    "system", "mode", "qid", "qtype", "question", "rewritten_query",
    "generation_model", "verifier_model", "support_threshold",
    "contradiction_threshold", "entail_ceiling", "cnn_support_threshold",
    "cnn_contradiction_threshold", "cnn_entail_ceiling", "answer", "claim",
    "verifier_status", "negated", "entailment", "contradiction", "neutral",
    "deberta_entailment", "deberta_contradiction", "deberta_neutral",
    "textcnn_entailment", "textcnn_contradiction", "textcnn_neutral",
    "ensemble_deberta_weight", "ensemble_textcnn_weight", "evidence_title", "evidence_url", "evidence_snippet", "human_ok",
]

# The two single-verifier modes and the ensemble use the same RAG generation path.
# This makes their support rates comparable: only the verifier changes. The
# unguarded baseline remains a direct LLM answer without retrieval.
SYSTEMS = (
    {
        "key": "guarded_rag",
        "label": "Guarded RAG",
        "guarded": True,
        "rewrite": True,
        "verifier": "deberta",
        "verify": True,
        "thresholds": DEBERTA_STARTING_THRESHOLDS,
    },
    {
        "key": "cnn_verification",
        "label": "CNN Verification",
        "guarded": True,
        "rewrite": True,
        "verifier": "textcnn",
        "verify": True,
        "thresholds": CNN_STARTING_THRESHOLDS,
    },
    {
        "key": "unguarded_baseline",
        "label": "Unguarded baseline",
        "guarded": False,
        "rewrite": False,
        "verifier": None,
        "verify": False,
        "thresholds": None,
    },
    {
        "key": "guarded_rag_cnn",
        "label": "Guarded RAG + CNN",
        "guarded": True,
        "rewrite": True,
        "verifier": "ensemble",
        "verify": True,
        "thresholds": {
            **ENSEMBLE_DEBERTA_THRESHOLDS,
            "cnn_entail": ENSEMBLE_CNN_THRESHOLDS["entail"],
            "cnn_contradict": ENSEMBLE_CNN_THRESHOLDS["contradict"],
            "cnn_entail_ceiling": ENSEMBLE_CNN_THRESHOLDS["entail_ceiling"],
        },
    },
)


def read_questions(path: Path, limit: int | None = None) -> list[dict]:
    if limit is not None and limit < 0:
        raise ValueError("Evaluation question limit cannot be negative.")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"qid", "qtype", "question"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Question CSV is missing required fields: {sorted(missing)}")
        rows = list(reader)
    if any(not row.get("question", "").strip() for row in rows):
        raise ValueError("Question CSV contains an empty question.")
    return rows if limit is None else rows[:limit]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _claim_records(pipe, question: str, answer, verification, mode: dict) -> list[dict]:
    """Return claim rows; baseline claims are extracted for review only, not verified."""
    if verification is not None:
        rows = []
        for verdict in verification.verdicts:
            best = verdict.best
            scores = best.scores if best else None
            chunk = best.chunk if best else None
            component_scores = best.model_scores if best else {}
            d_score = component_scores.get("DeBERTa")
            c_score = component_scores.get("TextCNN")
            rows.append({
                "claim": verdict.claim,
                "verifier_status": verdict.status.value,
                "negated": "1" if is_negated(verdict.claim) else "0",
                "entailment": f"{scores.entailment:.6f}" if scores else "",
                "contradiction": f"{scores.contradiction:.6f}" if scores else "",
                "neutral": f"{scores.neutral:.6f}" if scores else "",
                "deberta_entailment": f"{d_score.entailment:.6f}" if d_score else "",
                "deberta_contradiction": f"{d_score.contradiction:.6f}" if d_score else "",
                "deberta_neutral": f"{d_score.neutral:.6f}" if d_score else "",
                "textcnn_entailment": f"{c_score.entailment:.6f}" if c_score else "",
                "textcnn_contradiction": f"{c_score.contradiction:.6f}" if c_score else "",
                "textcnn_neutral": f"{c_score.neutral:.6f}" if c_score else "",
                "evidence_title": f"{chunk.doc_title} - {chunk.section}" if chunk else "",
                "evidence_url": chunk.url if chunk else "",
                "evidence_snippet": chunk.text[:500] if chunk else "",
            })
        return rows

    # Do not run claim-level verification for the unguarded condition. Claim
    # extraction happens after generation solely to create the human-review set.
    baseline_claims = extract_claims(question, answer.answer, pipe.llm)
    return [
        {
            "claim": claim,
            "verifier_status": "",
            "negated": "1" if is_negated(claim) else "0",
            "entailment": "",
            "contradiction": "",
            "neutral": "",
            "deberta_entailment": "", "deberta_contradiction": "", "deberta_neutral": "",
            "textcnn_entailment": "", "textcnn_contradiction": "", "textcnn_neutral": "",
            "evidence_title": "",
            "evidence_url": "",
            "evidence_snippet": "",
        }
        for claim in baseline_claims
    ]


def run_eval(pipe, questions: list[dict], progress=print) -> list[dict]:
    """Run 4 conditions for each question and return one row per factual claim."""
    rows: list[dict] = []
    total_runs = len(questions) * len(SYSTEMS)
    run_number = 0
    for question_row in questions:
        question = question_row["question"].strip()
        for mode in SYSTEMS:
            run_number += 1
            progress(f"[{run_number}/{total_runs}] {mode['label']}: {question}")
            threshold_values = mode["thresholds"]
            thresholds = (
                Thresholds(**threshold_values) if threshold_values is not None else Thresholds()
            )
            answer, verification = pipe.ask(
                question,
                guarded=mode["guarded"],
                rewrite=mode["rewrite"],
                verifier_model=mode["verifier"] or "deberta",
                run_verification=mode["verify"],
                thresholds=thresholds,
            )
            verifier_label = (
                pipe.get_verifier_description(mode["verifier"])
                if mode["verifier"] is not None else "Not run (unguarded baseline)"
            )
            base = {
                "system": mode["key"],
                "mode": mode["label"],
                "qid": question_row.get("qid", ""),
                "qtype": question_row.get("qtype", ""),
                "question": question,
                "rewritten_query": answer.rewritten_query or "",
                "generation_model": answer.model,
                "verifier_model": verifier_label,
                "support_threshold": f"{thresholds.entail:.3f}" if mode["verify"] else "",
                "contradiction_threshold": f"{thresholds.contradict:.3f}" if mode["verify"] else "",
                "entail_ceiling": f"{thresholds.entail_ceiling:.3f}" if mode["verify"] else "",
                "cnn_support_threshold": (f"{thresholds.cnn_entail:.3f}" if thresholds.cnn_entail is not None else ""),
                "cnn_contradiction_threshold": (f"{thresholds.cnn_contradict:.3f}" if thresholds.cnn_contradict is not None else ""),
                "cnn_entail_ceiling": (f"{thresholds.cnn_entail_ceiling:.3f}" if thresholds.cnn_entail_ceiling is not None else ""),
                "answer": answer.answer,
                "ensemble_deberta_weight": (
                    f"{getattr(verification, 'ensemble_deberta_weight', 0.5):.4f}"
                    if verification is not None and mode["verifier"] == "ensemble" else ""
                ),
                "ensemble_textcnn_weight": (
                    f"{getattr(verification, 'ensemble_textcnn_weight', 0.5):.4f}"
                    if verification is not None and mode["verifier"] == "ensemble" else ""
                ),
            }
            for claim_row in _claim_records(pipe, question, answer, verification, mode):
                rows.append({**base, **claim_row, "human_ok": ""})
    return rows
