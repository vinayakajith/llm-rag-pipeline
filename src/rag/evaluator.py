"""
RAG Evaluation module.

Implements a subset of the RAGAS evaluation framework philosophy:
  - Context Relevance: Are the retrieved chunks actually relevant?
  - Answer Faithfulness: Does the answer stay grounded in context?
  - Answer Relevance: Does the answer address the question?

These metrics stub out the LLM-judge approach (used in production RAGAS)
and provide a lightweight heuristic version that runs without API calls.
This demonstrates evaluation awareness — a key differentiator for senior
LLM engineering roles.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import mean
from typing import Sequence

import numpy as np

from .pipeline import QueryResult
from .vector_store import SearchResult


@dataclass
class EvalResult:
    """Evaluation scores for a single query."""

    question: str
    answer: str
    context_relevance: float       # [0, 1]: how relevant are retrieved chunks?
    answer_faithfulness: float     # [0, 1]: is the answer grounded in context?
    answer_relevance: float        # [0, 1]: does the answer address the question?

    @property
    def overall_score(self) -> float:
        return mean([self.context_relevance, self.answer_faithfulness, self.answer_relevance])

    def __str__(self) -> str:
        return (
            f"EvalResult(\n"
            f"  context_relevance  = {self.context_relevance:.3f}\n"
            f"  answer_faithfulness = {self.answer_faithfulness:.3f}\n"
            f"  answer_relevance   = {self.answer_relevance:.3f}\n"
            f"  overall_score      = {self.overall_score:.3f}\n"
            f")"
        )


@dataclass
class EvalSummary:
    """Aggregate stats across multiple query evaluations."""

    results: list[EvalResult]

    @property
    def mean_context_relevance(self) -> float:
        return mean(r.context_relevance for r in self.results)

    @property
    def mean_answer_faithfulness(self) -> float:
        return mean(r.answer_faithfulness for r in self.results)

    @property
    def mean_answer_relevance(self) -> float:
        return mean(r.answer_relevance for r in self.results)

    @property
    def mean_overall(self) -> float:
        return mean(r.overall_score for r in self.results)

    def __str__(self) -> str:
        return (
            f"\nEvalSummary (n={len(self.results)})\n"
            f"{'─'*40}\n"
            f"  Context Relevance:   {self.mean_context_relevance:.3f}\n"
            f"  Answer Faithfulness: {self.mean_answer_faithfulness:.3f}\n"
            f"  Answer Relevance:    {self.mean_answer_relevance:.3f}\n"
            f"{'─'*40}\n"
            f"  Overall Score:       {self.mean_overall:.3f}\n"
        )


class RAGEvaluator:
    """
    Heuristic evaluator for RAG pipeline outputs.

    In production, you'd use an LLM judge (like RAGAS) for each metric.
    These heuristics are fast and give a reasonable signal for development.

    Args:
        embedder: Optional embedder for semantic similarity scores.
                  Falls back to lexical overlap if not provided.
    """

    def __init__(self, embedder=None):
        self.embedder = embedder

    def evaluate(self, result: QueryResult) -> EvalResult:
        context = self._get_context_text(result.retrieved_chunks)
        return EvalResult(
            question=result.question,
            answer=result.answer,
            context_relevance=self._context_relevance(result.question, result.retrieved_chunks),
            answer_faithfulness=self._answer_faithfulness(result.answer, context),
            answer_relevance=self._answer_relevance(result.question, result.answer),
        )

    def evaluate_batch(self, results: list[QueryResult]) -> EvalSummary:
        return EvalSummary(results=[self.evaluate(r) for r in results])

    # ------------------------------------------------------------------ #
    # Metric implementations                                               #
    # ------------------------------------------------------------------ #

    def _context_relevance(self, question: str, chunks: list[SearchResult]) -> float:
        """
        Score how relevant the retrieved chunks are to the question.

        Method: average cosine similarity if embedder is available,
        otherwise use word-overlap Jaccard similarity as a proxy.
        """
        if not chunks:
            return 0.0

        if self.embedder is not None:
            q_vec = self.embedder.embed_query(question)
            chunk_vecs = np.stack([self.embedder.embed_query(r.document.content) for r in chunks])
            scores = (chunk_vecs @ q_vec).tolist()
            # Clamp to [0, 1] — cosine similarity can be negative
            return float(mean(max(0.0, s) for s in scores))

        # Fallback: Jaccard overlap between question and chunk tokens
        q_tokens = set(self._tokenize(question))
        scores = []
        for r in chunks:
            c_tokens = set(self._tokenize(r.document.content))
            if not q_tokens and not c_tokens:
                scores.append(0.0)
            else:
                intersection = len(q_tokens & c_tokens)
                union = len(q_tokens | c_tokens)
                scores.append(intersection / union if union > 0 else 0.0)

        return float(mean(scores))

    def _answer_faithfulness(self, answer: str, context: str) -> float:
        """
        Score whether the answer is grounded in the retrieved context.

        Heuristic: what fraction of named entities / key phrases in the
        answer also appear in the context? Penalizes hallucinated proper
        nouns and numbers.
        """
        if not context or not answer:
            return 0.0

        answer_lower = answer.lower()
        context_lower = context.lower()

        # Extract candidate "claims" — capitalized phrases and numbers
        claims = re.findall(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*|\d+\.?\d*", answer)

        if not claims:
            # No checkable claims; assume faithful
            return 1.0

        grounded = sum(1 for c in claims if c.lower() in context_lower)
        return grounded / len(claims)

    def _answer_relevance(self, question: str, answer: str) -> float:
        """
        Score whether the answer addresses the question.

        Uses keyword coverage: does the answer contain question keywords?
        For production, use an LLM judge.
        """
        if not answer or not question:
            return 0.0

        # Penalize non-answers
        non_answer_phrases = [
            "i don't know",
            "i don't have enough",
            "no information",
            "[mock response]",
        ]
        for phrase in non_answer_phrases:
            if phrase.lower() in answer.lower():
                return 0.1

        question_tokens = set(self._tokenize(question)) - self._stopwords()
        if not question_tokens:
            return 0.5

        answer_tokens = set(self._tokenize(answer))
        overlap = len(question_tokens & answer_tokens)
        return min(1.0, overlap / len(question_tokens))

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    @staticmethod
    def _stopwords() -> set[str]:
        return {
            "a", "an", "the", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "shall", "can",
            "what", "which", "who", "whom", "this", "that", "these",
            "those", "i", "we", "you", "he", "she", "it", "they",
            "and", "or", "but", "if", "in", "on", "at", "to", "for",
            "of", "with", "about", "as", "into", "through",
        }

    @staticmethod
    def _get_context_text(chunks: list[SearchResult]) -> str:
        return " ".join(r.document.content for r in chunks)
