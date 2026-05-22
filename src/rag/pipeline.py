"""
RAGPipeline: the top-level orchestrator.

Wires together DocumentProcessor → EmbeddingModel → VectorStore →
Retriever → Generator into a single, easy-to-use object.

This is the class a recruiter or engineer would look at first —
it should be clean, well-typed, and demonstrate good API design.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .document_processor import Document, DocumentProcessor
from .embeddings import BaseEmbedder, EmbeddingModel
from .generator import Generator, GeneratorResponse
from .retriever import Retriever
from .vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    """Full result from a RAG query — response + retrieval context."""

    question: str
    answer: str
    retrieved_chunks: list[SearchResult]
    response: GeneratorResponse
    retrieval_time_ms: float
    generation_time_ms: float

    @property
    def total_time_ms(self) -> float:
        return self.retrieval_time_ms + self.generation_time_ms

    def pretty_print(self) -> None:
        print(f"\n{'='*60}")
        print(f"Question: {self.question}")
        print(f"{'='*60}")
        print(f"\nAnswer:\n{self.answer}")
        print(f"\n{'-'*60}")
        print(f"Retrieved {len(self.retrieved_chunks)} chunks in {self.retrieval_time_ms:.0f}ms")
        for i, r in enumerate(self.retrieved_chunks, 1):
            src = r.document.metadata.get("filename", "unknown")
            print(f"  [{i}] {src} (score={r.score:.3f}) — {r.document.content[:100]}...")
        print(f"\nGeneration: {self.generation_time_ms:.0f}ms | Tokens: {self.response.total_tokens}")
        print(f"{'='*60}\n")


class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation pipeline.

    Quick start:
        pipeline = RAGPipeline.from_defaults()
        pipeline.ingest_directory("./data/docs")
        result = pipeline.query("What is the capital of France?")
        result.pretty_print()

    Full control:
        embedder = EmbeddingModel.create(backend="local")
        store = VectorStore(dim=embedder.dimension)
        pipeline = RAGPipeline(
            processor=DocumentProcessor(chunk_size=512, chunk_overlap=64),
            embedder=embedder,
            vector_store=store,
            retriever=Retriever(store, embedder, top_k=5, use_mmr=True),
            generator=Generator.create(backend="openai"),
        )
    """

    def __init__(
        self,
        processor: DocumentProcessor,
        embedder: BaseEmbedder,
        vector_store: VectorStore,
        retriever: Retriever,
        generator: Any,  # OpenAIGenerator | AnthropicGenerator | MockGenerator
    ):
        self.processor = processor
        self.embedder = embedder
        self.vector_store = vector_store
        self.retriever = retriever
        self.generator = generator

    # ------------------------------------------------------------------ #
    # Factory                                                              #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_defaults(
        cls,
        embedding_backend: str = "auto",
        generator_backend: str = "auto",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        top_k: int = 5,
        use_mmr: bool = True,
        persist_dir: str | Path | None = None,
        **kwargs,
    ) -> "RAGPipeline":
        """
        Build a pipeline with sensible defaults.
        All backends auto-detected from installed packages + env vars.
        """
        processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        embedder = EmbeddingModel.create(backend=embedding_backend)
        vector_store = VectorStore(dim=embedder.dimension, persist_dir=persist_dir)
        retriever = Retriever(
            vector_store=vector_store,
            embedder=embedder,
            top_k=top_k,
            use_mmr=use_mmr,
        )
        generator = Generator.create(backend=generator_backend, **kwargs)

        return cls(
            processor=processor,
            embedder=embedder,
            vector_store=vector_store,
            retriever=retriever,
            generator=generator,
        )

    @classmethod
    def load(cls, persist_dir: str | Path, **kwargs) -> "RAGPipeline":
        """Load a pipeline from a persisted index directory."""
        store = VectorStore.load(persist_dir)
        embedder = EmbeddingModel.create(**kwargs)
        retriever = Retriever(vector_store=store, embedder=embedder)
        generator = Generator.create(**kwargs)
        processor = DocumentProcessor()
        return cls(processor, embedder, store, retriever, generator)

    # ------------------------------------------------------------------ #
    # Ingestion                                                            #
    # ------------------------------------------------------------------ #

    def ingest_documents(self, documents: list[Document]) -> int:
        """
        Embed and store pre-chunked Document objects.
        Returns the number of documents added.
        """
        if not documents:
            return 0

        logger.info("Embedding %d chunks...", len(documents))
        texts = [doc.content for doc in documents]
        embeddings = self.embedder.embed_documents(texts)
        self.vector_store.add_documents(documents, embeddings)
        return len(documents)

    def ingest_text(self, text: str, metadata: dict | None = None) -> int:
        """Chunk and ingest a raw string."""
        docs = self.processor.load_text(text, metadata)
        return self.ingest_documents(docs)

    def ingest_file(self, path: str | Path) -> int:
        """Load, chunk, embed and store a single file."""
        docs = self.processor.load_file(path)
        return self.ingest_documents(docs)

    def ingest_directory(self, directory: str | Path) -> int:
        """Recursively ingest all .txt and .md files from a directory."""
        docs = self.processor.load_directory(directory)
        return self.ingest_documents(docs)

    # ------------------------------------------------------------------ #
    # Querying                                                             #
    # ------------------------------------------------------------------ #

    def query(self, question: str, k: int | None = None) -> QueryResult:
        """
        Answer a question using retrieved context.

        Args:
            question: The user's question.
            k: Number of chunks to retrieve (overrides default top_k).

        Returns:
            QueryResult with answer, retrieved chunks, and timing info.
        """
        if self.vector_store.count == 0:
            raise RuntimeError(
                "Vector store is empty. Call ingest_documents() or ingest_directory() first."
            )

        # Retrieve
        t0 = time.perf_counter()
        results = self.retriever.retrieve(question, k=k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        context = self.retriever.get_context_string(results)

        # Generate
        t1 = time.perf_counter()
        response = self.generator.generate(question=question, context=context)
        generation_ms = (time.perf_counter() - t1) * 1000

        logger.info(
            "Query: %r | retrieved=%d | retrieval=%.0fms | generation=%.0fms",
            question[:60],
            len(results),
            retrieval_ms,
            generation_ms,
        )

        return QueryResult(
            question=question,
            answer=response.answer,
            retrieved_chunks=results,
            response=response,
            retrieval_time_ms=retrieval_ms,
            generation_time_ms=generation_ms,
        )

    def batch_query(self, questions: list[str], k: int | None = None) -> list[QueryResult]:
        """Run multiple queries and return results in order."""
        return [self.query(q, k=k) for q in questions]

    # ------------------------------------------------------------------ #
    # Info                                                                 #
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        return (
            f"RAGPipeline(\n"
            f"  embedder={self.embedder},\n"
            f"  store={self.vector_store},\n"
            f"  generator={self.generator.__class__.__name__}\n"
            f")"
        )
