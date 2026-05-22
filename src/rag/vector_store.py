"""
Vector store for similarity search.

Wraps FAISS with a clean interface and adds:
  - Persistence (save/load index to disk)
  - Metadata storage alongside vectors
  - Fallback to a pure-numpy brute-force index if FAISS isn't installed

FAISS is Facebook's library for billion-scale nearest-neighbor search.
It's orders of magnitude faster than brute-force for large corpora because
it uses approximate nearest-neighbor (ANN) algorithms like IVF and HNSW.
For small datasets (<10k docs), the difference is negligible, but it's
good practice to use it from the start.
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .document_processor import Document

logger = logging.getLogger(__name__)


class SearchResult(NamedTuple):
    """A single search result with its score and source document."""

    document: Document
    score: float  # cosine similarity in [0, 1]; higher is more relevant


# ------------------------------------------------------------------ #
# Index backends                                                       #
# ------------------------------------------------------------------ #


class _NumpyIndex:
    """
    Brute-force cosine similarity search using numpy.
    O(n) per query — fine for corpora up to ~5k documents.
    """

    def __init__(self, dim: int):
        self.dim = dim
        self._vectors: np.ndarray | None = None

    def add(self, vectors: np.ndarray) -> None:
        if self._vectors is None:
            self._vectors = vectors.astype(np.float32)
        else:
            self._vectors = np.vstack([self._vectors, vectors.astype(np.float32)])

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self._vectors is None or len(self._vectors) == 0:
            return np.array([]), np.array([])
        # Cosine similarity via dot product (vectors should be unit-normalized)
        scores = self._vectors @ query.astype(np.float32)
        k = min(k, len(scores))
        top_k = np.argsort(scores)[::-1][:k]
        return scores[top_k], top_k

    @property
    def ntotal(self) -> int:
        return len(self._vectors) if self._vectors is not None else 0


class _FAISSIndex:
    """FAISS IndexFlatIP (inner product = cosine sim for unit vectors)."""

    def __init__(self, dim: int):
        import faiss

        self.dim = dim
        self._index = faiss.IndexFlatIP(dim)

    def add(self, vectors: np.ndarray) -> None:
        import faiss

        vectors = vectors.astype(np.float32)
        # L2-normalize so inner product == cosine similarity
        faiss.normalize_L2(vectors)
        self._index.add(vectors)

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        import faiss

        query = query.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(query)
        k = min(k, self._index.ntotal)
        if k == 0:
            return np.array([]), np.array([])
        scores, indices = self._index.search(query, k)
        return scores[0], indices[0]

    @property
    def ntotal(self) -> int:
        return self._index.ntotal


# ------------------------------------------------------------------ #
# VectorStore                                                          #
# ------------------------------------------------------------------ #


class VectorStore:
    """
    Stores document embeddings and serves similarity queries.

    Args:
        dim: Dimensionality of embedding vectors.
        use_faiss: Force FAISS usage (raises ImportError if not installed).
                   Default: auto-detect.
        persist_dir: If set, the index is saved here after every add() call.
    """

    def __init__(
        self,
        dim: int,
        use_faiss: bool | None = None,
        persist_dir: str | Path | None = None,
    ):
        self.dim = dim
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self._documents: list[Document] = []

        if use_faiss is True:
            self._index = _FAISSIndex(dim)
            self._backend = "faiss"
        elif use_faiss is False:
            self._index = _NumpyIndex(dim)
            self._backend = "numpy"
        else:
            try:
                self._index = _FAISSIndex(dim)
                self._backend = "faiss"
                logger.info("Using FAISS index (dim=%d)", dim)
            except ImportError:
                self._index = _NumpyIndex(dim)
                self._backend = "numpy"
                logger.info("FAISS not installed; using numpy brute-force index (dim=%d)", dim)

    # ------------------------------------------------------------------ #
    # Adding documents                                                     #
    # ------------------------------------------------------------------ #

    def add_documents(self, documents: list[Document], embeddings: np.ndarray) -> None:
        """
        Add a batch of documents and their embeddings.

        Args:
            documents: List of Document objects (must match embeddings length).
            embeddings: Array of shape (N, dim).
        """
        assert len(documents) == len(embeddings), (
            f"documents/embeddings length mismatch: {len(documents)} vs {len(embeddings)}"
        )
        self._index.add(embeddings)
        self._documents.extend(documents)

        if self.persist_dir:
            self.save(self.persist_dir)

        logger.info("Added %d documents. Total: %d", len(documents), self.count)

    # ------------------------------------------------------------------ #
    # Querying                                                             #
    # ------------------------------------------------------------------ #

    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[SearchResult]:
        """
        Return the top-k most similar documents.

        Args:
            query_embedding: 1-D array of shape (dim,).
            k: Number of results to return.
        """
        if self.count == 0:
            return []

        scores, indices = self._index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores, indices):
            if idx < 0 or idx >= len(self._documents):
                continue
            results.append(SearchResult(document=self._documents[idx], score=float(score)))

        return results

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def save(self, directory: str | Path) -> None:
        """Persist index and metadata to disk."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        # Save document metadata
        meta_path = directory / "metadata.pkl"
        with open(meta_path, "wb") as f:
            pickle.dump({"documents": self._documents, "dim": self.dim, "backend": self._backend}, f)

        # Save vectors (backend-specific)
        if self._backend == "faiss":
            import faiss

            faiss.write_index(self._index._index, str(directory / "index.faiss"))
        else:
            np.save(str(directory / "index.npy"), self._index._vectors)

        logger.info("Saved index to %s", directory)

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        """Load a previously saved VectorStore."""
        directory = Path(directory)

        with open(directory / "metadata.pkl", "rb") as f:
            meta = pickle.load(f)

        store = cls(dim=meta["dim"], use_faiss=(meta["backend"] == "faiss"))
        store._documents = meta["documents"]

        if meta["backend"] == "faiss":
            import faiss

            store._index._index = faiss.read_index(str(directory / "index.faiss"))
        else:
            vectors = np.load(str(directory / "index.npy"))
            if vectors is not None:
                store._index._vectors = vectors

        logger.info("Loaded index from %s (%d docs)", directory, store.count)
        return store

    # ------------------------------------------------------------------ #
    # Properties                                                           #
    # ------------------------------------------------------------------ #

    @property
    def count(self) -> int:
        return self._index.ntotal

    def __repr__(self) -> str:
        return f"VectorStore(backend={self._backend}, docs={self.count}, dim={self.dim})"
