"""Keep verification working when the main NLI model cannot be loaded."""

from __future__ import annotations

import logging
import re
import time

from satyameter.local_text import normalize_text
from satyameter.verification.guards import support_problem
from satyameter.verification.nli import NLIModel, NLIScores

logger = logging.getLogger(__name__)

SMALL_NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
RETRY_AFTER_S = 600
_WORD_RE = re.compile(r"[a-z]+|\d+")
_NEGATION_RE = re.compile(r"\b(never|not|no|none|neither|nor|cannot)\b|n't\b", re.IGNORECASE)
_GLUE = {"a", "an", "the", "in", "on", "at", "of", "to", "by", "and", "is", "are", "was", "were"}


class KeywordVerifier:
    """Last resort: word overlap. It cannot detect contradictions or changed word order."""

    description = "Keyword-match fallback (not an AI fact check)"

    def predict(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        results = []
        for evidence, claim in pairs:
            clean_claim = normalize_text(claim)
            clean_evidence = normalize_text(evidence)
            terms = set(_WORD_RE.findall(clean_claim.lower())) - _GLUE
            found = set(_WORD_RE.findall(clean_evidence.lower()))
            coverage = len(terms & found) / len(terms) if terms else 0.0
            blocked = _NEGATION_RE.search(clean_claim) or support_problem(clean_claim, clean_evidence)
            score = coverage if coverage >= 0.85 and not blocked else coverage * 0.5
            results.append(NLIScores(score, 0.0, 1.0 - score))
        return results


class ResilientNLI:
    """Try the configured model, then a smaller one, then keyword matching."""

    def __init__(self, primary, backups=None):
        self.primary = primary
        if backups is None:
            backups = [
                NLIModel(SMALL_NLI_MODEL, max_length=primary.max_length, cpu_threads=primary.cpu_threads),
                KeywordVerifier(),
            ]
        self.backups = backups
        self.active = primary
        self.notice = ""
        self._failed_at = 0.0

    @property
    def model_name(self) -> str:
        return getattr(self.active, "model_name", "keyword-match")

    @property
    def description(self) -> str:
        return self.active.description

    def predict(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        if not pairs:
            return []
        if self.active is not self.primary and time.monotonic() - self._failed_at > RETRY_AFTER_S:
            self.active, self.notice = self.primary, ""
        chain = [self.primary, *self.backups]
        for model in chain[chain.index(self.active):]:
            try:
                scores = model.predict(pairs)
            except (RuntimeError, OSError, MemoryError, ImportError) as exc:
                logger.warning("Verifier %s failed: %s", model.description, exc)
                self._failed_at = time.monotonic()
                continue
            self.active = model
            self.notice = "" if model is self.primary else (
                f"The main verification model could not be loaded. Used instead: {model.description}."
            )
            return scores
        raise RuntimeError("No verification model could be run.")
