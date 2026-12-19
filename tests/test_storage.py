from types import SimpleNamespace

from satyameter.ingestion.chunker import Chunk
from satyameter.storage import SQLiteStore
from satyameter.verification.nli import NLIScores
from satyameter.verification.verifier import ClaimVerdict, Status


def test_save_run_and_read_back_claims(tmp_path):
    chunk = Chunk("c1", "Penicillin", "https://example.org/penicillin", "Discovery", 0,
                  "Alexander Fleming discovered penicillin in 1928.")
    evidence = SimpleNamespace(
        chunk=chunk,
        scores=NLIScores(0.96, 0.02, 0.02),
    )
    answer = SimpleNamespace(
        question="Who discovered penicillin?",
        rewritten_query="Who discovered penicillin?",
        answer="Alexander Fleming discovered penicillin in 1928 [1].",
        model="fake:test",
    )
    verdict = ClaimVerdict("Alexander Fleming discovered penicillin in 1928.", Status.SUPPORTED, evidence, [evidence])
    verification = SimpleNamespace(
        verdicts=[verdict], faithfulness=1.0, contradiction_rate=0.0,
        coverage=1.0, latency_s=0.05,
    )

    store = SQLiteStore(tmp_path / "history.sqlite")
    run_id = store.save_run(
        answer, verification, "Guarded RAG",
        verifier_model="DeBERTa NLI (standalone: cross-encoder/nli-deberta-v3-base)",
    )
    runs = store.recent_runs(5)
    claims = store.claims_for_run(run_id)

    assert len(runs) == 1
    assert runs[0]["question"] == answer.question
    assert runs[0]["rewritten_query"] == answer.rewritten_query
    assert runs[0]["model"] == answer.model
    assert runs[0]["verifier_model"].startswith("DeBERTa NLI (standalone")
    assert len(claims) == 1
    assert runs[0]["claim_count"] == 1
    assert claims[0]["status"] == "SUPPORTED"
    assert claims[0]["evidence_url"] == chunk.url


def test_history_limit_is_bounded(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite")
    assert store.recent_runs(0) == []
    assert store.recent_runs(1000) == []


def test_history_migrates_existing_database_and_records_verifier(tmp_path):
    import sqlite3

    path = tmp_path / "legacy_history.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript(
            """
            CREATE TABLE runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL, question TEXT NOT NULL, rewritten_query TEXT,
                mode TEXT NOT NULL, model TEXT NOT NULL, answer TEXT NOT NULL,
                faithfulness REAL, contradiction_rate REAL, coverage REAL, latency_s REAL NOT NULL
            );
            CREATE TABLE claims (
                claim_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL REFERENCES runs(run_id), claim TEXT NOT NULL,
                status TEXT NOT NULL, entailment REAL, contradiction REAL, neutral REAL,
                evidence_title TEXT, evidence_url TEXT, evidence_text TEXT
            );
            INSERT INTO runs (created_at,question,mode,model,answer,latency_s)
            VALUES ('2026-01-01T00:00:00+00:00','old question','Guarded RAG','groq:test','answer',0.1);
            """
        )
    store = SQLiteStore(path)
    legacy = store.recent_runs(1)[0]
    assert "verifier_model" in legacy and legacy["verifier_model"] is None
    migrated_claims = store.claims_for_run(1)
    with sqlite3.connect(path) as db:
        claim_columns = {row[1] for row in db.execute("PRAGMA table_info(claims)").fetchall()}
    assert {
        "deberta_entailment", "deberta_contradiction", "deberta_neutral",
        "textcnn_entailment", "textcnn_contradiction", "textcnn_neutral",
    }.issubset(claim_columns)
    with sqlite3.connect(path) as db:
        run_columns = {row[1] for row in db.execute("PRAGMA table_info(runs)").fetchall()}
    assert {"ensemble_deberta_weight", "ensemble_textcnn_weight",
            "deberta_support_rate", "textcnn_support_rate",
            "support_score_method"}.issubset(run_columns)


def test_history_distinguishes_deberta_and_textcnn_runs(tmp_path):
    from types import SimpleNamespace

    store = SQLiteStore(tmp_path / "history.sqlite")
    answer = SimpleNamespace(
        question="A factual question?", rewritten_query="A factual question",
        answer="A generated answer.", model="groq:openai/gpt-oss-20b",
    )
    verification = SimpleNamespace(
        verdicts=[], faithfulness=0.0, contradiction_rate=0.0,
        coverage=0.0, latency_s=0.2,
    )
    from satyameter.verification.verifier import Thresholds
    store.save_run(
        answer, verification, "Guarded RAG", "DeBERTa NLI (standalone)",
        thresholds=Thresholds(0.55, 0.90, 0.20), total_elapsed_s=1.2,
    )
    store.save_run(
        answer, verification, "Guarded RAG + CNN",
        "DeBERTa + TextCNN NLI ensemble (50/50 NLI probability average)",
        thresholds=Thresholds(0.55, 0.90, 0.20, 0.55, 0.90, 0.20), total_elapsed_s=1.5,
    )
    rows = store.recent_runs(2)
    assert rows[0]["mode"] == "Guarded RAG + CNN"
    assert rows[0]["verifier_model"] == "DeBERTa + TextCNN NLI ensemble (50/50 NLI probability average)"
    assert rows[1]["mode"] == "Guarded RAG"
    assert rows[1]["verifier_model"] == "DeBERTa NLI (standalone)"
    assert rows[0]["model"] == rows[1]["model"] == "groq:openai/gpt-oss-20b"
    assert rows[0]["support_threshold"] == 0.55
    assert rows[0]["contradiction_threshold"] == 0.90
    assert rows[0]["entail_ceiling"] == 0.20
    assert rows[0]["cnn_support_threshold"] == 0.55
    assert rows[0]["cnn_contradiction_threshold"] == 0.90
    assert rows[0]["cnn_entail_ceiling"] == 0.20
    assert rows[0]["total_elapsed_s"] == 1.5
    assert rows[1]["support_threshold"] == 0.55
    assert rows[1]["total_elapsed_s"] == 1.2


def test_history_stores_true_unguarded_run_without_verifier_or_scores(tmp_path):
    from types import SimpleNamespace

    store = SQLiteStore(tmp_path / "history.sqlite")
    answer = SimpleNamespace(
        question="What is the capital of Atlantis?", rewritten_query=None,
        answer="Atlantis is fictional.", model="groq:openai/gpt-oss-20b",
    )
    run_id = store.save_run(
        answer, None, "Unguarded baseline", verifier_model=None
    )
    row = store.recent_runs(1)[0]
    assert row["run_id"] == run_id
    assert row["verifier_model"] is None
    assert row["faithfulness"] is None
    assert row["support_score_method"] == "not_run"
    assert row["contradiction_rate"] is None
    assert row["coverage"] is None
    assert row["latency_s"] == 0.0
    assert store.claims_for_run(run_id) == []


def test_history_persists_both_component_scores_for_combined_verification(tmp_path):
    from types import SimpleNamespace
    from satyameter.verification.verifier import Thresholds

    chunk = Chunk(
        "c-ensemble", "Penicillin", "https://example.org/penicillin", "Discovery", 0,
        "Alexander Fleming discovered penicillin in 1928.",
    )
    d_score = NLIScores(0.98, 0.01, 0.01)
    c_score = NLIScores(0.60, 0.10, 0.30)
    evidence = SimpleNamespace(
        chunk=chunk,
        scores=NLIScores(0.942, 0.019, 0.039),
        context_chunks=[],
        model_scores={"DeBERTa": d_score, "TextCNN": c_score},
    )
    answer = SimpleNamespace(
        question="Who discovered penicillin?", rewritten_query="penicillin discovery",
        answer="Fleming discovered penicillin.", model="groq:test",
    )
    verdict = ClaimVerdict("Fleming discovered penicillin.", Status.SUPPORTED, evidence, [evidence])
    verification = SimpleNamespace(
        verdicts=[verdict], faithfulness=0.933, contradiction_rate=0.0,
        coverage=1.0, latency_s=0.1,
        ensemble_deberta_weight=0.9, ensemble_textcnn_weight=0.1,
        deberta_support_rate=1.0, textcnn_support_rate=0.33,
    )
    store = SQLiteStore(tmp_path / "history.sqlite")
    run_id = store.save_run(
        answer, verification, "Guarded RAG + CNN",
        "DeBERTa + TextCNN NLI ensemble (50/50 NLI probability average)",
        thresholds=Thresholds(0.55, 0.90, 0.20, 0.55, 0.90, 0.20),
    )
    claim = store.claims_for_run(run_id)[0]
    history = store.recent_runs(1)[0]
    assert history["ensemble_deberta_weight"] == 0.9
    assert history["ensemble_textcnn_weight"] == 0.1
    assert history["deberta_support_rate"] == 1.0
    assert history["textcnn_support_rate"] == 0.33
    assert history["faithfulness"] == 0.933
    assert history["support_score_method"] == "weighted_component_support_rate"
    assert claim["deberta_entailment"] == 0.98
    assert claim["textcnn_entailment"] == 0.60
    assert claim["entailment"] == evidence.scores.entailment



def test_history_timestamp_is_displayed_in_ist_without_changing_stored_utc():
    from satyameter.storage import format_ist_timestamp

    assert format_ist_timestamp("2026-11-16T18:44:50+00:00") == "17-Nov-2026 12:14:50 AM IST"
    assert format_ist_timestamp("2026-11-16T18:44:50") == "17-Nov-2026 12:14:50 AM IST"
    assert format_ist_timestamp(None) == "—"


def test_history_saves_ensemble_weights_even_when_no_claim_has_evidence(tmp_path):
    from types import SimpleNamespace

    store = SQLiteStore(tmp_path / "history.sqlite")
    answer = SimpleNamespace(
        question="A question?", rewritten_query=None, answer="An answer.", model="groq:test"
    )
    verification = SimpleNamespace(
        verdicts=[], faithfulness=None, contradiction_rate=None, coverage=None, latency_s=0.1,
        ensemble_deberta_weight=0.9, ensemble_textcnn_weight=0.1,
    )
    store.save_run(
        answer, verification, "Guarded RAG + CNN",
        "DeBERTa + TextCNN NLI ensemble (90%/10% NLI probability average)",
    )
    row = store.recent_runs(1)[0]
    assert row["ensemble_deberta_weight"] == 0.9
    assert row["ensemble_textcnn_weight"] == 0.1
