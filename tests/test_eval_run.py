from types import SimpleNamespace

from satyameter.evaluation.run import FIELDS, SYSTEMS, read_questions, run_eval
from satyameter.verification.verifier import ClaimVerdict, Status


class FakeLLM:
    def generate(self, system, user, *, temperature=0.0, max_tokens=1024):
        return '["An answer contains a factual statement."]'


class FakePipe:
    def __init__(self):
        self.calls = []
        self.llm = FakeLLM()

    def ask(self, question, **kwargs):
        self.calls.append((question, kwargs))
        answer = SimpleNamespace(
            answer=f"Answer for {question}",
            rewritten_query="Rewritten query" if kwargs["rewrite"] else None,
            model="fake:llm",
        )
        verification = None
        if kwargs["run_verification"]:
            verification = SimpleNamespace(
                verdicts=[ClaimVerdict("An answer contains a factual statement.", Status.SUPPORTED, None, [])]
            )
        return answer, verification

    def get_verifier_description(self, key):
        return {
            "deberta": "DeBERTa NLI (standalone)",
            "textcnn": "TextCNN NLI (standalone)",
            "ensemble": "DeBERTa + TextCNN NLI ensemble (50/50 NLI probability average)",
        }[key]


def test_evaluation_runs_all_four_modes_for_each_question():
    pipe = FakePipe()
    questions = [
        {"qid": "Q1", "qtype": "in_kb", "question": "Question one?"},
        {"qid": "Q2", "qtype": "false_premise", "question": "Question two?"},
    ]
    rows = run_eval(pipe, questions, progress=lambda _: None)

    assert len(pipe.calls) == 8
    assert [entry[1]["verifier_model"] for entry in pipe.calls[:4]] == [
        "deberta", "textcnn", "deberta", "ensemble"
    ]
    assert [entry[1]["guarded"] for entry in pipe.calls[:4]] == [True, True, False, True]
    assert [entry[1]["rewrite"] for entry in pipe.calls[:4]] == [True, True, False, True]
    combined_thresholds = SYSTEMS[3]["thresholds"]
    assert combined_thresholds["entail"] == 0.55
    assert combined_thresholds["cnn_entail"] == 0.55
    assert combined_thresholds["contradict"] == combined_thresholds["cnn_contradict"] == 0.90
    assert combined_thresholds["entail_ceiling"] == combined_thresholds["cnn_entail_ceiling"] == 0.20
    assert [row["system"] for row in rows if row["qid"] == "Q1"] == [
        "guarded_rag", "cnn_verification", "unguarded_baseline", "guarded_rag_cnn"
    ]
    baseline = next(row for row in rows if row["system"] == "unguarded_baseline")
    assert baseline["verifier_status"] == ""
    assert baseline["verifier_model"] == "Not run (unguarded baseline)"
    assert baseline["support_threshold"] == ""
    assert baseline["human_ok"] == ""
    assert next(row for row in rows if row["system"] == "guarded_rag")['rewritten_query'] == "Rewritten query"
    assert set(rows[0]) == set(FIELDS)
    assert len(SYSTEMS) == 4


def test_read_questions_zero_limit_returns_no_questions(tmp_path):
    import csv

    path = tmp_path / "questions.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["qid", "qtype", "question"])
        writer.writeheader()
        writer.writerow({"qid": "Q1", "qtype": "in_kb", "question": "Question?"})
    assert read_questions(path, limit=0) == []


def test_read_questions_requires_fields(tmp_path):
    import csv
    import pytest

    path = tmp_path / "bad_questions.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question"])
        writer.writeheader()
        writer.writerow({"question": "Question?"})
    with pytest.raises(ValueError, match="missing required fields"):
        read_questions(path)
