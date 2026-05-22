"""
Integration tests for the full RAG pipeline.

Uses MockEmbedder and MockGenerator so these tests run
without any API keys or model downloads.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag.embeddings import MockEmbedder
from rag.generator import MockGenerator
from rag.document_processor import Document, DocumentProcessor
from rag.vector_store import VectorStore
from rag.retriever import Retriever
from rag.pipeline import RAGPipeline
from rag.evaluator import RAGEvaluator


@pytest.fixture
def mock_pipeline():
    """A fully wired pipeline using mock backends — no API keys needed."""
    embedder = MockEmbedder(dim=64)
    store = VectorStore(dim=64, use_faiss=False)
    processor = DocumentProcessor(chunk_size=200, chunk_overlap=20)
    retriever = Retriever(store, embedder, top_k=3, use_mmr=False)
    generator = MockGenerator()
    return RAGPipeline(
        processor=processor,
        embedder=embedder,
        vector_store=store,
        retriever=retriever,
        generator=generator,
    )


@pytest.fixture
def populated_pipeline(mock_pipeline):
    """Pipeline pre-loaded with sample documents."""
    docs = [
        "The Transformer model uses self-attention to process sequences in parallel.",
        "BERT is a bidirectional transformer pre-trained on masked language modeling.",
        "GPT uses a causal (left-to-right) language model pre-training objective.",
        "RAG combines a retriever and a generator to reduce hallucination.",
        "Vector databases store embeddings for fast approximate nearest-neighbor search.",
        "FAISS is an open-source library from Meta for efficient similarity search.",
        "Cosine similarity measures the angle between two vectors, ignoring magnitude.",
        "Chunking splits documents into smaller pieces to fit within context windows.",
    ]
    for i, text in enumerate(docs):
        mock_pipeline.ingest_text(text, metadata={"doc_id": str(i)})
    return mock_pipeline


class TestVectorStore:
    def test_add_and_search(self):
        store = VectorStore(dim=32, use_faiss=False)
        embedder = MockEmbedder(dim=32)

        docs = [Document(content=f"document {i}") for i in range(5)]
        embs = embedder.embed_documents([d.content for d in docs])
        store.add_documents(docs, embs)

        assert store.count == 5

        query_emb = embedder.embed_query("document 2")
        results = store.search(query_emb, k=3)
        assert len(results) == 3
        # The mock embedder is hash-based, so "document 2" → same vector every time
        assert results[0].document.content == "document 2"

    def test_empty_store_returns_empty(self):
        store = VectorStore(dim=32, use_faiss=False)
        query = np.random.rand(32).astype(np.float32)
        results = store.search(query, k=5)
        assert results == []

    def test_persistence(self, tmp_path):
        store = VectorStore(dim=32, use_faiss=False)
        embedder = MockEmbedder(dim=32)
        docs = [Document(content="persistent doc", metadata={"key": "val"})]
        embs = embedder.embed_documents([d.content for d in docs])
        store.add_documents(docs, embs)
        store.save(tmp_path)

        loaded = VectorStore.load(tmp_path)
        assert loaded.count == 1
        assert loaded._documents[0].content == "persistent doc"
        assert loaded._documents[0].metadata["key"] == "val"


class TestEmbeddings:
    def test_mock_embedder_deterministic(self):
        embedder = MockEmbedder(dim=64)
        v1 = embedder.embed_query("hello world")
        v2 = embedder.embed_query("hello world")
        np.testing.assert_array_equal(v1, v2)

    def test_mock_embedder_different_texts(self):
        embedder = MockEmbedder(dim=64)
        v1 = embedder.embed_query("hello world")
        v2 = embedder.embed_query("completely different text")
        assert not np.allclose(v1, v2)

    def test_mock_embedder_unit_normalized(self):
        embedder = MockEmbedder(dim=64)
        v = embedder.embed_query("test")
        norm = np.linalg.norm(v)
        assert abs(norm - 1.0) < 1e-6

    def test_embed_documents_shape(self):
        embedder = MockEmbedder(dim=64)
        texts = ["doc one", "doc two", "doc three"]
        embs = embedder.embed_documents(texts)
        assert embs.shape == (3, 64)


class TestPipeline:
    def test_query_returns_result(self, populated_pipeline):
        result = populated_pipeline.query("What is FAISS?")
        assert result.question == "What is FAISS?"
        assert result.answer
        assert len(result.retrieved_chunks) > 0

    def test_retrieves_relevant_chunks(self, populated_pipeline):
        """MockEmbedder is hash-based, so semantic relevance won't work,
        but we can check that we get the right number of results."""
        result = populated_pipeline.query("transformer attention", k=3)
        assert len(result.retrieved_chunks) == 3

    def test_timing_info_present(self, populated_pipeline):
        result = populated_pipeline.query("test query")
        assert result.retrieval_time_ms >= 0
        assert result.generation_time_ms >= 0

    def test_empty_store_raises(self, mock_pipeline):
        with pytest.raises(RuntimeError, match="empty"):
            mock_pipeline.query("any question")

    def test_ingest_file(self, mock_pipeline, tmp_path):
        test_file = tmp_path / "test.txt"
        test_file.write_text("This is test file content for ingestion.")
        n = mock_pipeline.ingest_file(test_file)
        assert n >= 1
        assert mock_pipeline.vector_store.count >= 1

    def test_batch_query(self, populated_pipeline):
        questions = ["What is BERT?", "How does RAG work?"]
        results = populated_pipeline.batch_query(questions)
        assert len(results) == 2
        assert results[0].question == questions[0]
        assert results[1].question == questions[1]


class TestEvaluator:
    def test_evaluate_returns_scores_in_range(self, populated_pipeline):
        result = populated_pipeline.query("What is cosine similarity?")
        evaluator = RAGEvaluator()
        eval_result = evaluator.evaluate(result)

        assert 0.0 <= eval_result.context_relevance <= 1.0
        assert 0.0 <= eval_result.answer_faithfulness <= 1.0
        assert 0.0 <= eval_result.answer_relevance <= 1.0
        assert 0.0 <= eval_result.overall_score <= 1.0

    def test_evaluate_batch(self, populated_pipeline):
        questions = ["transformer model", "vector database", "cosine similarity"]
        results = populated_pipeline.batch_query(questions)
        evaluator = RAGEvaluator()
        summary = evaluator.evaluate_batch(results)

        assert len(summary.results) == 3
        assert 0.0 <= summary.mean_overall <= 1.0

    def test_empty_answer_low_relevance(self):
        evaluator = RAGEvaluator()
        score = evaluator._answer_relevance("What is Python?", "")
        assert score == 0.0

    def test_non_answer_penalized(self):
        evaluator = RAGEvaluator()
        score = evaluator._answer_relevance("What is X?", "I don't know.")
        assert score < 0.5
