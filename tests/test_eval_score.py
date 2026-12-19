from satyameter.evaluation.score import accuracy_svg, detector_prf, format_report, hallucination_rate, labelled, summarize_eval


def row(system, status, ok):
    return {"system": system, "verifier_status": status, "human_ok": ok}


ROWS = [
    row("rag", "SUPPORTED", "1"),
    row("rag", "SUPPORTED", "1"),
    row("rag", "SUPPORTED", "0"),     # missed hallucination
    row("rag", "NOT_FOUND", "0"),     # caught
    row("rag", "CONTRADICTED", "1"),  # false alarm
    row("unguarded", "NOT_FOUND", "0"),
    row("unguarded", "SUPPORTED", "1"),
    row("unguarded", "SUPPORTED", ""),  # unlabelled, must be ignored
]


def test_blank_labels_are_ignored():
    assert len(labelled(ROWS)) == 7


def test_hallucination_rate():
    rag = [r for r in labelled(ROWS) if r["system"] == "rag"]
    assert hallucination_rate(rag) == 2 / 5
    assert hallucination_rate([]) is None


def test_detector_confusion_matrix_and_prf():
    d = detector_prf(labelled(ROWS))
    assert (d["tp"], d["fp"], d["fn"], d["tn"]) == (2, 1, 1, 3)
    assert d["precision"] == 2 / 3 and d["recall"] == 2 / 3
    assert abs(d["f1"] - 2 / 3) < 1e-9


def test_guard_reduces_hallucination_rate_in_summary():
    s = summarize_eval(ROWS)["systems"]["rag"]
    assert s["hallucination_rate"] == 2 / 5
    assert s["passed_by_guard"] == 3 / 5
    assert s["hallucination_rate_after_guard"] == 1 / 3


def test_report_renders_without_data_errors():
    text = format_report(summarize_eval(ROWS))
    assert "Human-labelled claims: 7" in text and "| rag |" in text
    assert "Contradiction-only detector" in text
    assert "NOT_FOUND" in text


def test_empty_detector_gives_none_not_crash():
    d = detector_prf([])
    assert d["precision"] is None and d["recall"] is None and d["f1"] is None


def test_not_found_is_separate_from_contradiction_only_detector():
    from satyameter.evaluation.score import contradiction_detector_prf

    rows = [
        row("rag", "NOT_FOUND", "1"),      # true claim absent from corpus
        row("rag", "CONTRADICTED", "0"),  # false claim with conflict
        row("rag", "SUPPORTED", "1"),
    ]
    unsupported = detector_prf(rows)
    contrad_only = contradiction_detector_prf(rows)
    assert (unsupported["tp"], unsupported["fp"]) == (1, 1)
    assert (contrad_only["tp"], contrad_only["fp"]) == (1, 0)


def test_human_labelled_verified_row_without_status_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="without verifier_status"):
        summarize_eval([row("guarded_rag", "", "1")])


def test_unguarded_baseline_can_be_human_labelled_without_verifier_status():
    summary = summarize_eval([
        row("unguarded_baseline", "", "1"),
        row("unguarded_baseline", "", "0"),
        row("unguarded_baseline", "", "1"),
    ])
    baseline = summary["systems"]["unguarded_baseline"]
    assert baseline["factual_accuracy"] == 2 / 3
    assert baseline["hallucination_rate"] == 1 / 3
    assert baseline["verified_claims"] == 0
    assert baseline["detector"] is None
    assert baseline["passed_by_guard"] is None


def test_accuracy_chart_is_generated_from_human_labels_only():
    rows = [
        row("guarded_rag", "SUPPORTED", "1"),
        row("guarded_rag", "NOT_FOUND", "0"),
        row("cnn_verification", "SUPPORTED", "1"),
        row("cnn_verification", "NOT_FOUND", "0"),
        row("unguarded_baseline", "", "1"),
        row("unguarded_baseline", "", "0"),
        row("guarded_rag_cnn", "SUPPORTED", "1"),
        row("guarded_rag_cnn", "NOT_FOUND", "1"),
    ]
    svg = accuracy_svg(summarize_eval(rows))
    assert "Four-mode factual accuracy" in svg
    assert "Guarded RAG" in svg and "CNN Verification" in svg
    assert "Unguarded baseline" in svg and "Guarded RAG + CNN" in svg
    assert "50.0%" in svg


def test_all_four_modes_remain_in_report_and_chart_before_labels():
    from satyameter.evaluation.score import SYSTEM_LABELS

    modes = [
        "guarded_rag", "cnn_verification", "unguarded_baseline", "guarded_rag_cnn"
    ]
    rows = [
        {"system": mode, "verifier_status": "", "human_ok": ""}
        for mode in modes
    ]
    summary = summarize_eval(rows)
    assert list(summary["systems"]) == modes
    assert all(summary["systems"][mode]["n"] == 0 for mode in modes)
    svg = accuracy_svg(summary)
    for mode in modes:
        assert SYSTEM_LABELS[mode] in svg
    assert svg.count("Not enough labelled claims") == 4
