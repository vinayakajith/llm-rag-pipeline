"""
Retriever: ties together embedding generation and vector search.

This is the "R" in RAG. Given a user query, it:
  1. Embeds the query using the same model used for documents
  2. Searches the vector store for the top-k most similar chunks
  3. Optionally re-ranks results (MMR diversity or score threshold)
"""

from __future__ import annotations

import logging

import numpy as np

from .embeddings import BaseEmbedder
from .vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """
    Retrieves relevant document chunks for a query.

    Args:
        vector_store: The VectorStore to search.
        embedder: The embedding model to encode queries.
        top_k: Number of chunks to retrieve by default.
        score_threshold: Minimum cosine similarity to include a result.
                         Set to 0.0 to disable filtering.
        use_mmr: If True, apply Maximal Marginal Relevance reranking to
                 reduce redundancy in retrieved chunks.
        mmr_lambda: Trade-off between relevance (1.0) and diversity (0.0).
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: BaseEmbedder,
        top_k: int = 5,
        score_threshold: float = 0.0,
        use_mmr: bool = False,
        mmr_lambda: float = 0.7,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.use_mmr = use_mmr
        self.mmr_lambda = mmr_lambda

    def retrieve(self, query: str, k: int | None = None) -> list[SearchResult]:
        """
        Retrieve the most relevant chunks for a query.

        Args:
            query: The user's question or search string.
            k: Override the default top_k for this query.

        Returns:
            List of SearchResult sorted by relevance (highest first).
        """
        k = k or self.top_k
        query_embedding = self.embedder.embed_query(query)

        # Fetch more candidates if we'll be filtering/reranking
        fetch_k = k * 3 if (self.use_mmr or self.score_threshold > 0) else k
        candidates = self.vector_store.search(query_embedding, k=fetch_k)

        # Apply score threshold
        if self.score_threshold > 0:
            before = len(candidates)
            candidates = [r for r in candidates if r.score >= self.score_threshold]
            logger.debug("Score threshold filtered %d -> %d results", before, len(candidates))

        if not candidates:
            logger.warning("No results above score threshold %.2f for query: %r", self.score_threshold, query)
            return []

        # MMR reranking
        if self.use_mmr and len(candidates) > k:
            candidates = self._mmr_rerank(candidates, query_embedding, k)
        else:
            candidates = candidates[:k]

        return candidates

    def _mmr_rerank(
        self,
        candidates: list[SearchResult],
        query_embedding: np.ndarray,
        k: int,
    ) -> list[SearchResult]:
        """
        Maximal Marginal Relevance (MMR) reranking.

        MMR balances relevance to the query against diversity among
        selected chunks. The formula:
          score(doc) = λ * sim(doc, query) - (1-λ) * max_sim(doc, selected)

        λ=1 → pure relevance ranking (same as no MMR)
        λ=0 → pure diversity (maximally different chunks)
        λ=0.7 → good default: mostly relevant, but not just paraphrases
        """
        selected: list[SearchResult] = []
        remaining = list(candidates)

        # Get the embedding vectors for candidates
        # We reconstruct them from the embedder for MMR similarity computation
        candidate_embeddings = np.stack(
            [self.embedder.embed_query(r.document.content) for r in remaining]
        )

        selected_indices: list[int] = []

        for _ in range(min(k, len(remaining))):
            if not selected_indices:
                # First pick: highest relevance
                best_idx = int(np.argmax([r.score for r in remaining]))
            else:
                # MMR score: relevance - redundancy
                relevance = np.array([r.score for r in remaining])

                # Similarity to already-selected docs
                selected_vecs = candidate_embeddings[selected_indices]
                redundancy = (candidate_embeddings @ selected_vecs.T).max(axis=1)

                mmr_scores = self.mmr_lambda * relevance - (1 - self.mmr_lambda) * redundancy
                best_idx = int(np.argmax(mmr_scores))

            selected.append(remaining[best_idx])
            selected_indices.append(best_idx)
            remaining.pop(best_idx)
            candidate_embeddings = np.delete(candidate_embeddings, best_idx, axis=0)
            # Reindex selected_indices after deletion
            selected_indices = list(range(len(selected_indices)))

        return selected

    def get_context_string(self, results: list[SearchResult], max_chars: int = 4000) -> str:
        """
        Format retrieved chunks into a context string for the LLM prompt.

        Truncates at max_chars to stay within context window limits.
        """
        parts = []
        total = 0

        for i, result in enumerate(results, 1):
            source = result.document.metadata.get("filename", result.document.metadata.get("source", "unknown"))
            chunk = f"[{i}] (source: {source}, score: {result.score:.3f})\n{result.document.content}"
            if total + len(chunk) > max_chars:
                break
            parts.append(chunk)
            total += len(chunk)

        return "\n\n---\n\n".join(parts)
