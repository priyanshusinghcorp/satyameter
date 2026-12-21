"""One object that wires the whole system together. The CLI, dashboard and evaluation all use it."""

from __future__ import annotations

import logging

from satyameter.config import Settings, get_settings
from satyameter.generation.rag import RagAnswer, answer_question
from satyameter.llm import get_llm
from satyameter.verification.fallback import ResilientNLI
from satyameter.retrieval.index import SentenceTransformerEmbedder, VectorIndex
from satyameter.verification.factory import (
    build_deberta_verifier, build_textcnn_verifier, build_ensemble_verifier, verifier_description,
)
from satyameter.verification.textcnn import TextCNN
from satyameter.verification.verifier import Thresholds, Verification, verify_answer

logger = logging.getLogger(__name__)

UNGUARDED_SYSTEM = (
    "You are a helpful assistant. Answer the question concisely "
    "(at most five sentences) from your own knowledge."
)


class Satyameter:
    def __init__(self, settings: Settings | None = None, index=None, llm=None, nli=None, textcnn=None):
        self.settings = settings or get_settings()
        s = self.settings
        self.index = index or VectorIndex.load(s.index_dir, SentenceTransformerEmbedder(s.embed_model))
        self.llm = llm
        if self.llm is None:
            try:
                self.llm = get_llm(s)
            except RuntimeError as exc:  # no key: verification still works
                logger.warning("Running without a language model: %s", exc)
        # Each mode selects its own verifier. The combined mode uses an equal
        # 50/50 split for its component support-rate score and NLI probabilities.
        self.deberta = nli or ResilientNLI(build_deberta_verifier(s))
        self.textcnn = textcnn or TextCNN(
            s.textcnn_checkpoint, s.textcnn_vocab, cpu_threads=s.cpu_threads
        )
        # Backward-compatible alias for callers that explicitly inject an NLI.
        self.nli = self.deberta
        self.verifier_description = verifier_description(self.deberta, "deberta")

    def get_verifier(self, model_key: str = "deberta"):
        if model_key == "deberta":
            return self.deberta
        if model_key == "textcnn":
            return build_textcnn_verifier(self.settings, self.textcnn)
        if model_key == "ensemble":
            return build_ensemble_verifier(self.settings, self.deberta, self.textcnn)
        raise ValueError("verifier_model must be 'deberta', 'textcnn', or 'ensemble'.")

    def get_verifier_description(self, model_key: str = "deberta") -> str:
        verifier = self.get_verifier(model_key)
        return verifier_description(verifier, model_key)

    def answer_unguarded(self, question: str) -> RagAnswer:
        """Baseline: the LLM answers from memory, with no retrieval."""
        if self.llm is None:
            raise ValueError("The unguarded baseline needs a language model. Add GROQ_API_KEY or pick a guarded mode.")
        reply = self.llm.generate(UNGUARDED_SYSTEM, question, temperature=0.0, max_tokens=1024)
        return RagAnswer(question, reply, [], self.llm.name)

    def answer_rag(self, question: str, rewrite: bool = True, index=None) -> RagAnswer:
        active_index = index or self.index
        return answer_question(
            question, active_index, self.llm, k=self.settings.top_k, rewrite=rewrite
        )

    def verify(
        self, answer: RagAnswer, thresholds: Thresholds = Thresholds(),
        verifier_model: str = "deberta", index=None,
    ) -> Verification:
        s = self.settings
        verifier = self.get_verifier(verifier_model)
        return verify_answer(
            answer, index or self.index, self.llm, verifier, thresholds,
            claim_k=s.claim_k, max_evidence=s.max_evidence,
        )

    def verify_provided_answer(
        self,
        question: str,
        answer_text: str,
        thresholds: Thresholds = Thresholds(),
        verifier_model: str = "deberta",
        index=None,
    ):
        """Verify text supplied by the user without asking the LLM to answer it."""
        clean_question = " ".join(str(question).split())
        clean_answer = str(answer_text or "").strip()
        if not clean_question:
            raise ValueError("Question cannot be empty.")
        if not clean_answer:
            raise ValueError("Paste an answer to verify.")
        if len(clean_question) > self.settings.max_question_chars:
            raise ValueError(
                f"Question is too long. Keep it under {self.settings.max_question_chars} characters."
            )
        if len(clean_answer) > 12000:
            raise ValueError("The answer is too long. Keep it under 12,000 characters.")
        active_index = index or self.index
        hits = active_index.search(clean_question, k=self.settings.top_k)
        supplied = RagAnswer(
            question=clean_question,
            answer=clean_answer,
            hits=hits,
            model="User-provided answer",
            rewritten_query=None,
        )
        return supplied, self.verify(
            supplied, thresholds, verifier_model=verifier_model, index=active_index
        )

    def ask(
        self,
        question: str,
        guarded: bool = True,
        thresholds: Thresholds = Thresholds(),
        rewrite: bool = True,
        verifier_model: str = "deberta",
        run_verification: bool = True,
        index=None,
    ):
        """Run one selected pipeline and return its answer and verification.

        The unguarded baseline skips retrieval and claim verification. All other
        modes use the verifier selected by ``verifier_model``.
        """
        clean_question = " ".join(str(question).split())
        if not clean_question:
            raise ValueError("Question cannot be empty.")
        if len(clean_question) > self.settings.max_question_chars:
            raise ValueError(
                f"Question is too long. Keep it under {self.settings.max_question_chars} characters."
            )
        question = clean_question
        answer = (
            self.answer_rag(question, rewrite=rewrite, index=index)
            if guarded else self.answer_unguarded(question)
        )
        if not run_verification:
            return answer, None
        return answer, self.verify(
            answer, thresholds, verifier_model=verifier_model, index=index
        )
