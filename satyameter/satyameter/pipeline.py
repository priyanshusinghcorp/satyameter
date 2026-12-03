"""One object that wires the whole system together. The CLI, dashboard and evaluation all use it."""

from __future__ import annotations

from satyameter.config import Settings, get_settings
from satyameter.generation.rag import RagAnswer, answer_question
from satyameter.llm import get_llm
from satyameter.retrieval.index import SentenceTransformerEmbedder, VectorIndex
from satyameter.verification.factory import (
    build_deberta_verifier, build_textcnn_verifier, build_ensemble_verifier, verifier_description,
)
from satyameter.verification.textcnn import TextCNN
from satyameter.verification.verifier import Thresholds, Verification, verify_answer

UNGUARDED_SYSTEM = (
    "You are a helpful assistant. Answer the question concisely "
    "(at most five sentences) from your own knowledge."
)


class Satyameter:
    def __init__(self, settings: Settings | None = None, index=None, llm=None, nli=None, textcnn=None):
        self.settings = settings or get_settings()
        s = self.settings
        self.index = index or VectorIndex.load(s.index_dir, SentenceTransformerEmbedder(s.embed_model))
        self.llm = llm or get_llm(s)
        # Standalone modes use one model. The dedicated RAG + CNN mode calls
        # the 90/10 DeBERTa/TextCNN weighted soft-voting ensemble.
        self.deberta = nli or build_deberta_verifier(s)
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
        reply = self.llm.generate(UNGUARDED_SYSTEM, question, temperature=0.0, max_tokens=1024)
        return RagAnswer(question, reply, [], self.llm.name)

    def answer_rag(self, question: str, rewrite: bool = True) -> RagAnswer:
        return answer_question(
            question, self.index, self.llm, k=self.settings.top_k, rewrite=rewrite
        )

    def verify(
        self, answer: RagAnswer, thresholds: Thresholds = Thresholds(),
        verifier_model: str = "deberta",
    ) -> Verification:
        s = self.settings
        verifier = self.get_verifier(verifier_model)
        return verify_answer(
            answer, self.index, self.llm, verifier, thresholds,
            claim_k=s.claim_k, max_evidence=s.max_evidence,
        )

    def ask(
        self,
        question: str,
        guarded: bool = True,
        thresholds: Thresholds = Thresholds(),
        rewrite: bool = True,
        verifier_model: str = "deberta",
        run_verification: bool = True,
    ):
        """Return ``(answer, verification)`` for one independently selected path.

        ``guarded`` controls whether RAG passages are provided during answer
        generation. ``verifier_model`` selects DeBERTa, TextCNN, or the dedicated
        90/10 DeBERTa+TextCNN weighted soft-voting ensemble. Set ``run_verification=False`` for a true unguarded
        baseline: direct generation without claim extraction, retrieval or
        post-generation verification.
        """
        answer = self.answer_rag(question, rewrite=rewrite) if guarded else self.answer_unguarded(question)
        if not run_verification:
            return answer, None
        return answer, self.verify(answer, thresholds, verifier_model=verifier_model)
