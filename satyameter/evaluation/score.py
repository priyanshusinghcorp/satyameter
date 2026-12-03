"""Compute end-to-end factual and verifier metrics from independently labelled claims.

human_ok: 1 = factually correct, 0 = factually incorrect/fabricated.
Blank means not reviewed or genuinely undecidable. NOT_FOUND is not itself a
false claim; it means evidence support was not established in the searched corpus.
"""

from __future__ import annotations

import csv
from pathlib import Path

REQUIRED_FIELDS = {"system", "human_ok"}
VALID_STATUSES = {"SUPPORTED", "CONTRADICTED", "NOT_FOUND"}
SYSTEM_LABELS = {
    "guarded_rag": "Guarded RAG",
    "cnn_verification": "CNN Verification",
    "unguarded_baseline": "Unguarded baseline",
    "guarded_rag_cnn": "Guarded RAG + CNN",
}


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Evaluation CSV is missing required columns: {sorted(missing)}")
        rows = list(reader)
    for line, row in enumerate(rows, start=2):
        status = (row.get("verifier_status") or "").strip().upper()
        if status and status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid verifier_status '{status}' on CSV row {line}. "
                f"Expected one of {sorted(VALID_STATUSES)}."
            )
        row["verifier_status"] = status
        row["human_ok"] = (row.get("human_ok") or "").strip()
        if row["human_ok"] not in ("", "0", "1"):
            raise ValueError(f"human_ok must be blank, 0, or 1 on CSV row {line}.")
    return rows


def labelled(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r.get("human_ok", "").strip() in ("0", "1")]


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def factual_accuracy(rows: list[dict]) -> float | None:
    rows = labelled(rows)
    return _ratio(sum(r["human_ok"] == "1" for r in rows), len(rows))


def hallucination_rate(rows: list[dict]) -> float | None:
    """Fraction of human-labelled claims judged factually incorrect."""
    rows = labelled(rows)
    return _ratio(sum(r["human_ok"] == "0" for r in rows), len(rows))


def _binary_metrics(rows: list[dict], predicted_positive) -> dict:
    tp = sum(r["human_ok"] == "0" and predicted_positive(r) for r in rows)
    fp = sum(r["human_ok"] == "1" and predicted_positive(r) for r in rows)
    fn = sum(r["human_ok"] == "0" and not predicted_positive(r) for r in rows)
    tn = sum(r["human_ok"] == "1" and not predicted_positive(r) for r in rows)
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = None if precision is None or recall is None or (precision + recall) == 0 else (
        2 * precision * recall / (precision + recall)
    )
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


def detector_prf(rows: list[dict]) -> dict:
    """Predict 'not evidence-supported' when status is NOT_FOUND or CONTRADICTED."""
    verified = [r for r in rows if r.get("verifier_status") in VALID_STATUSES]
    return _binary_metrics(verified, lambda r: r["verifier_status"] != "SUPPORTED")


def contradiction_detector_prf(rows: list[dict]) -> dict:
    """Conservative detector: predict a possible false claim only on CONTRADICTED."""
    verified = [r for r in rows if r.get("verifier_status") in VALID_STATUSES]
    return _binary_metrics(verified, lambda r: r["verifier_status"] == "CONTRADICTED")


def summarize_eval(rows: list[dict]) -> dict:
    # Preserve the mode inventory before filtering unlabelled claims. This ensures
    # the four-mode report/chart still includes every evaluated mode even when a
    # reviewer has not labelled any claims from one (or all) of those modes yet.
    all_systems = {r.get("system", "") for r in rows if r.get("system")}
    rows = labelled(rows)
    present_systems = {r["system"] for r in rows}
    four_mode_keys = ["guarded_rag", "cnn_verification", "unguarded_baseline", "guarded_rag_cnn"]
    if all_systems.intersection(four_mode_keys):
        systems = four_mode_keys + sorted(all_systems - set(four_mode_keys))
    else:
        systems = sorted(present_systems)
    out: dict = {"n_labelled": len(rows), "systems": {}, "overall": None, "contradiction_detector": None}
    verified_rows = [r for r in rows if r.get("verifier_status") in VALID_STATUSES]
    if verified_rows:
        out["overall"] = detector_prf(verified_rows)
        out["contradiction_detector"] = contradiction_detector_prf(verified_rows)

    for system in systems:
        sys_rows = [r for r in rows if r["system"] == system]
        if not sys_rows:
            out["systems"][system] = {
                "n": 0, "correct": 0, "incorrect": 0, "factual_accuracy": None,
                "hallucination_rate": None, "verified_claims": 0, "passed_by_guard": None,
                "hallucination_rate_after_guard": None, "detector": None,
                "contradiction_detector": None,
                "statuses": {status: 0 for status in sorted(VALID_STATUSES)},
            }
            continue
        verified = [r for r in sys_rows if r.get("verifier_status") in VALID_STATUSES]
        if system != "unguarded_baseline" and len(verified) != len(sys_rows):
            raise ValueError(
                f"System '{system}' has human-labelled claims without verifier_status. "
                "Only the pure unguarded_baseline condition may omit verification."
            )
        statuses = {
            status: sum(r.get("verifier_status") == status for r in verified)
            for status in sorted(VALID_STATUSES)
        }
        out["systems"][system] = {
            "n": len(sys_rows),
            "correct": sum(r["human_ok"] == "1" for r in sys_rows),
            "incorrect": sum(r["human_ok"] == "0" for r in sys_rows),
            "factual_accuracy": factual_accuracy(sys_rows),
            "hallucination_rate": hallucination_rate(sys_rows),
            "verified_claims": len(verified),
            "passed_by_guard": _ratio(statuses["SUPPORTED"], len(verified)) if verified else None,
            "hallucination_rate_after_guard": hallucination_rate(
                [r for r in sys_rows if r.get("verifier_status") == "SUPPORTED"]
            ) if verified else None,
            "detector": detector_prf(verified) if verified else None,
            "contradiction_detector": contradiction_detector_prf(verified) if verified else None,
            "statuses": statuses,
        }
    return out


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _metric_table(scopes: list[tuple[str, dict]]) -> list[str]:
    lines = [
        "| Scope | TP | FP | FN | TN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in scopes:
        lines.append(
            f"| {name} | {d['tp']} | {d['fp']} | {d['fn']} | {d['tn']} "
            f"| {_pct(d['precision'])} | {_pct(d['recall'])} | {_pct(d['f1'])} |"
        )
    return lines


def format_report(summary: dict) -> str:
    lines = [
        f"Human-labelled claims: {summary['n_labelled']}",
        "",
        "## Four-mode factual accuracy (independent human labels)",
        "",
        "| Mode | Labelled claims | Correct | Incorrect | Factual accuracy | Hallucination rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in summary["systems"].items():
        display_name = SYSTEM_LABELS.get(name, name)
        lines.append(
            f"| {display_name} | {s['n']} | {s['correct']} | {s['incorrect']} "
            f"| {_pct(s['factual_accuracy'])} | {_pct(s['hallucination_rate'])} |"
        )

    lines += [
        "",
        "Factual accuracy = Correct / (Correct + Incorrect). This is calculated from independent human labels, "
        "not from the model's own status or the dashboard Faithfulness Score.",
        "",
        "## Evidence-verifier performance",
        "",
        "Positive prediction = NOT_FOUND or CONTRADICTED. This measures lack of evidence support, "
        "not factual falsity; a true claim may be absent from the corpus. The unguarded baseline has no verifier, "
        "so verifier precision/recall/F1 are not applicable to that mode.",
        "",
    ]
    scopes = []
    for name, s in summary["systems"].items():
        if s["detector"] is not None:
            scopes.append((SYSTEM_LABELS.get(name, name), s["detector"]))
    if scopes:
        lines += _metric_table(scopes)
    else:
        lines.append("No verified claims have been labelled yet.")

    lines += ["", "## Contradiction-only detector", "",
              "Positive prediction = CONTRADICTED only. NOT_FOUND remains an unverified/unknown outcome.", ""]
    contradiction_scopes = [
        (SYSTEM_LABELS.get(name, name), s["contradiction_detector"]) for name, s in summary["systems"].items()
        if s["contradiction_detector"] is not None
    ]
    if contradiction_scopes:
        lines += _metric_table(contradiction_scopes)
    else:
        lines.append("No verified claims have been labelled yet.")

    lines += ["", "## Verifier status distribution", "",
              "| System | Supported | Contradicted | Not found |", "|---|---:|---:|---:|"]
    for name, s in summary["systems"].items():
        if s["verified_claims"]:
            lines.append(
                f"| {SYSTEM_LABELS.get(name, name)} | {s['statuses']['SUPPORTED']} | {s['statuses']['CONTRADICTED']} "
                f"| {s['statuses']['NOT_FOUND']} |"
            )
    lines += ["", "Interpretation: the dashboard evidence-grounded score is Supported / all extracted claims. "
              "It is not factual accuracy and is not used in the factual-accuracy calculation."]
    return "\n".join(lines)


def accuracy_svg(summary: dict) -> str:
    """Return a dependency-free SVG bar chart of human-labelled factual accuracy."""
    systems = summary.get("systems", {})
    order = ["guarded_rag", "cnn_verification", "unguarded_baseline", "guarded_rag_cnn"]
    names = [key for key in order if key in systems]
    names += [key for key in systems if key not in names]
    width = 1000
    row_height = 76
    height = 150 + max(1, len(names)) * row_height
    label_x = 30
    bar_x = 300
    bar_width = 560
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="30" y="42" font-family="Arial, sans-serif" font-size="25" font-weight="700" fill="#111111">Four-mode factual accuracy</text>',
        '<text x="30" y="72" font-family="Arial, sans-serif" font-size="14" fill="#555555">Calculated from independently reviewed human_ok labels</text>',
    ]
    y = 118
    for index, key in enumerate(names):
        metric = systems[key]
        accuracy = metric.get("factual_accuracy")
        label = SYSTEM_LABELS.get(key, key)
        n = int(metric.get("n", 0))
        parts.append(f'<text x="{label_x}" y="{y+22}" font-family="Arial, sans-serif" font-size="17" fill="#111111">{_svg_escape(label)}</text>')
        parts.append(f'<text x="{label_x}" y="{y+45}" font-family="Arial, sans-serif" font-size="12" fill="#666666">{n} labelled claims</text>')
        parts.append(f'<rect x="{bar_x}" y="{y}" width="{bar_width}" height="30" rx="4" fill="#e9edf2"/>')
        if accuracy is None:
            value_text = "Not enough labelled claims"
            parts.append(f'<text x="{bar_x+12}" y="{y+21}" font-family="Arial, sans-serif" font-size="13" fill="#555555">{value_text}</text>')
        else:
            bounded = max(0.0, min(1.0, float(accuracy)))
            fill_width = bar_width * bounded
            color = "#26734d" if bounded >= 0.75 else "#a97824" if bounded >= 0.5 else "#9d4646"
            parts.append(f'<rect x="{bar_x}" y="{y}" width="{fill_width:.1f}" height="30" rx="4" fill="{color}"/>')
            parts.append(f'<text x="{bar_x+bar_width+18}" y="{y+21}" font-family="Arial, sans-serif" font-size="16" font-weight="700" fill="#111111">{bounded:.1%}</text>')
        y += row_height
    parts.append(f'<text x="{bar_x}" y="{height-18}" font-family="Arial, sans-serif" font-size="12" fill="#666666">0%</text>')
    parts.append(f'<text x="{bar_x+bar_width-26}" y="{height-18}" font-family="Arial, sans-serif" font-size="12" fill="#666666">100%</text>')
    parts.append('</svg>')
    return "\n".join(parts)

def _svg_escape(value: str) -> str:
    return (str(value).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;").replace("'", "&apos;"))
