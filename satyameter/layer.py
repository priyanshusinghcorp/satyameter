"""The fact-check layer: call check_answer() on the output of any AI.

    from satyameter.layer import check_answer
    report = check_answer("Who discovered penicillin?", "Alexander Fleming, in 1928.")
    print(report["verdict"], report["claims"])
"""

from __future__ import annotations

from functools import lru_cache


def overall_verdict(verification) -> tuple[str, str]:
    """Summarize claim results. 'Not found' is never reported as false."""
    statuses = [v.status.value for v in verification.verdicts] if verification else []
    if not statuses:
        return "NOTHING_TO_CHECK", "No factual claims were found in this answer."
    if "CONTRADICTED" in statuses:
        count = statuses.count("CONTRADICTED")
        return "CONFLICTS_WITH_SOURCES", f"{count} of {len(statuses)} claims conflict with the sources."
    supported = statuses.count("SUPPORTED")
    if supported == len(statuses):
        return "SUPPORTED", f"All {supported} claims are backed by the retrieved sources."
    if supported:
        return "PARTLY_SUPPORTED", f"{supported} of {len(statuses)} claims are backed; the rest are unverified."
    return "UNVERIFIED", "The sources could not confirm any claim. This does not prove the answer false."


@lru_cache(maxsize=1)
def _pipeline():
    from satyameter.pipeline import Satyameter

    return Satyameter()


def check_answer(question: str, answer: str, *, live_search: bool = True, pipeline=None) -> dict:
    """Verify an AI answer and return a plain dictionary."""
    pipe = pipeline or _pipeline()
    index, notices = pipe.index, []
    if live_search:
        from satyameter.ingestion.live_wikipedia import fetch_live_wikipedia_chunks
        from satyameter.retrieval.augmented import AugmentedSearchIndex

        try:
            index = AugmentedSearchIndex(pipe.index, fetch_live_wikipedia_chunks(question))
        except Exception as exc:  # offline: the bundled corpus still works
            notices.append(f"Live search unavailable: {exc}")
    _, result = pipe.verify_provided_answer(question, answer, index=index)
    code, message = overall_verdict(result)
    return {
        "verdict": code,
        "message": message,
        "support_rate": result.faithfulness,
        "contradiction_rate": result.contradiction_rate,
        "coverage": result.coverage,
        "notices": [*notices, *result.notices],
        "claims": [
            {
                "claim": v.claim,
                "status": v.status.value,
                "note": v.note,
                "entailment": v.best.scores.entailment if v.best else None,
                "contradiction": v.best.scores.contradiction if v.best else None,
                "neutral": v.best.scores.neutral if v.best else None,
                "source": v.best.chunk.doc_title if v.best else None,
                "url": v.best.chunk.url if v.best else None,
                "evidence_snippet": v.best.chunk.text[:300] if v.best else None,
            }
            for v in result.verdicts
        ],
    }
