"""
Embedding model abstraction.

Supports three backends (tried in priority order):
  1. sentence-transformers  – local, free, no API key needed
  2. OpenAI embeddings      – cloud, requires OPENAI_API_KEY
  3. MockEmbeddings         – deterministic random vectors for testing

The fallback chain means the project always runs even without API keys,
which is important for CI and for anyone cloning the repo cold.
"""

from __future__ import annotations

import hashlib
import logging
import os
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Abstract base                                                        #
# ------------------------------------------------------------------ #


class BaseEmbedder(ABC):
    """Common interface for all embedding backends."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of the embedding vectors."""
        ...

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of documents. Returns shape (N, dim)."""
        ...

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query string. Returns shape (dim,)."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(dim={self.dimension})"


# ------------------------------------------------------------------ #
# Concrete backends                                                    #
# ------------------------------------------------------------------ #


class SentenceTransformerEmbedder(BaseEmbedder):
    """
    Local embeddings via sentence-transformers.

    Uses 'all-MiniLM-L6-v2' by default — a 22M-parameter model that
    produces 384-d vectors and runs fast on CPU. Great for prototyping;
    swap to 'all-mpnet-base-v2' for production quality.
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer  # lazy import

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        logger.info("Loaded sentence-transformer model: %s", model_name)

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self._model.encode([text], convert_to_numpy=True, show_progress_bar=False)[0]


class OpenAIEmbedder(BaseEmbedder):
    """
    Cloud embeddings via OpenAI's text-embedding-3-small model.

    Requires OPENAI_API_KEY in environment.
    text-embedding-3-small: 1536-d vectors, ~$0.02/1M tokens.
    """

    MODEL = "text-embedding-3-small"
    DIM = 1536

    def __init__(self, api_key: str | None = None):
        import openai  # lazy import

        self._client = openai.OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])
        logger.info("Using OpenAI embeddings (%s)", self.MODEL)

    @property
    def dimension(self) -> int:
        return self.DIM

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        response = self._client.embeddings.create(model=self.MODEL, input=texts)
        return np.array([item.embedding for item in response.data], dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class MockEmbedder(BaseEmbedder):
    """
    Deterministic pseudo-random embeddings for testing.

    Uses a hash of the text as the RNG seed, so the same text always
    produces the same vector — no randomness between runs, which makes
    tests reproducible. Not semantically meaningful, but great for CI.
    """

    def __init__(self, dim: int = 384):
        self._dim = dim
        logger.warning(
            "Using MockEmbedder — vectors are random, not semantic. "
            "Install sentence-transformers for real embeddings."
        )

    @property
    def dimension(self) -> int:
        return self._dim

    def _text_to_vector(self, text: str) -> np.ndarray:
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**31)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(self._dim).astype(np.float32)
        return vec / np.linalg.norm(vec)  # unit-normalize like real embeddings

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._text_to_vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._text_to_vector(text)


# ------------------------------------------------------------------ #
# Factory                                                              #
# ------------------------------------------------------------------ #


class EmbeddingModel:
    """
    Auto-selects the best available embedding backend.

    Priority: sentence-transformers > OpenAI > Mock

    You can also force a backend by passing backend='openai' | 'local' | 'mock'.
    """

    @staticmethod
    def create(
        backend: str = "auto",
        model_name: str | None = None,
        openai_api_key: str | None = None,
    ) -> BaseEmbedder:
        if backend == "local":
            return SentenceTransformerEmbedder(model_name or SentenceTransformerEmbedder.DEFAULT_MODEL)

        if backend == "openai":
            return OpenAIEmbedder(openai_api_key)

        if backend == "mock":
            return MockEmbedder()

        # Auto-detect
        try:
            return SentenceTransformerEmbedder(model_name or SentenceTransformerEmbedder.DEFAULT_MODEL)
        except ImportError:
            logger.info("sentence-transformers not installed, trying OpenAI...")

        try:
            return OpenAIEmbedder(openai_api_key)
        except (ImportError, KeyError):
            logger.info("OpenAI not available, falling back to MockEmbedder.")

        return MockEmbedder()
