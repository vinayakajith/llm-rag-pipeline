#!/usr/bin/env python3
"""
RAG Pipeline CLI

Usage examples:
  # Ingest documents and query interactively
  python cli.py ingest --dir ./data/sample_docs
  python cli.py query --question "What is machine learning?"

  # One-shot ingest + query
  python cli.py run --dir ./data/sample_docs --question "What is a transformer model?"

  # Run the demo (no setup needed)
  python cli.py demo
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag.pipeline import RAGPipeline
from rag.evaluator import RAGEvaluator

INDEX_DIR = Path(".rag_index")


def cmd_ingest(args: argparse.Namespace) -> None:
    """Ingest documents into the vector store."""
    pipeline = RAGPipeline.from_defaults(
        persist_dir=INDEX_DIR,
        embedding_backend=args.embedding_backend,
    )

    total = 0
    if args.dir:
        n = pipeline.ingest_directory(args.dir)
        print(f"  Ingested {n} chunks from {args.dir}")
        total += n
    if args.file:
        for f in args.file:
            n = pipeline.ingest_file(f)
            print(f"  Ingested {n} chunks from {f}")
            total += n

    print(f"\n✓ Total: {total} chunks indexed → {INDEX_DIR}")


def cmd_query(args: argparse.Namespace) -> None:
    """Query a pre-built index."""
    if not INDEX_DIR.exists():
        print("No index found. Run `python cli.py ingest` first.")
        sys.exit(1)

    pipeline = RAGPipeline.load(INDEX_DIR)

    result = pipeline.query(args.question, k=args.top_k)
    result.pretty_print()

    if args.eval:
        evaluator = RAGEvaluator(embedder=pipeline.embedder)
        eval_result = evaluator.evaluate(result)
        print(eval_result)


def cmd_run(args: argparse.Namespace) -> None:
    """One-shot ingest + query."""
    pipeline = RAGPipeline.from_defaults(
        embedding_backend=args.embedding_backend,
        generator_backend=args.generator_backend,
        top_k=args.top_k,
        use_mmr=not args.no_mmr,
    )

    if args.dir:
        n = pipeline.ingest_directory(args.dir)
        print(f"Ingested {n} chunks")
    if args.file:
        for f in args.file:
            n = pipeline.ingest_file(f)
            print(f"Ingested {n} chunks from {f}")

    result = pipeline.query(args.question, k=args.top_k)
    result.pretty_print()


def cmd_demo(args: argparse.Namespace) -> None:
    """Run a self-contained demo with synthetic documents."""
    print("\n🔍 RAG Pipeline Demo\n" + "=" * 50)

    sample_docs = [
        (
            "Introduction to Transformers",
            """The Transformer architecture, introduced in 'Attention Is All You Need' (Vaswani et al., 2017),
            revolutionized natural language processing. Unlike RNNs, Transformers process all tokens in parallel
            using self-attention mechanisms. The key innovation is the attention formula:
            Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V
            This allows the model to relate tokens regardless of their distance in the sequence.
            BERT (2018) and GPT (2018) were the first large-scale pre-trained Transformers.""",
        ),
        (
            "Retrieval-Augmented Generation",
            """RAG (Lewis et al., 2020) combines parametric memory (the LLM's weights) with
            non-parametric memory (a retrieved document store). The pipeline is:
            1. Index: chunk documents, embed them, store in a vector DB.
            2. Retrieve: embed the query, find top-k similar chunks via ANN search.
            3. Generate: pass retrieved context + query to an LLM.
            RAG reduces hallucination and allows knowledge to be updated without retraining.
            Key metric: context relevance measures whether retrieved chunks are actually useful.""",
        ),
        (
            "Vector Databases",
            """Vector databases store high-dimensional embeddings and support approximate nearest-neighbor
            (ANN) search. Popular choices:
            - FAISS (Meta): In-memory, extremely fast, supports billion-scale search.
            - Pinecone: Managed cloud vector DB with real-time updates.
            - Weaviate: Open-source with built-in ML models.
            - ChromaDB: Lightweight, great for local development.
            The core data structure in FAISS is the IVF (Inverted File Index), which clusters
            vectors into Voronoi cells for sub-linear query time.""",
        ),
        (
            "LLM Evaluation",
            """Evaluating LLM outputs is hard because correctness is often subjective.
            Common approaches:
            - BLEU/ROUGE: n-gram overlap with reference answers (fast but shallow).
            - BERTScore: semantic similarity via contextual embeddings.
            - LLM-as-judge: Use a stronger model (e.g., GPT-4) to score responses.
            - RAGAS: RAG-specific metrics: context relevance, faithfulness, answer relevance.
            Faithfulness measures whether the answer is grounded in retrieved context,
            which directly addresses hallucination risk.""",
        ),
    ]

    print("Building pipeline with auto-detected backends...")
    pipeline = RAGPipeline.from_defaults(use_mmr=True)
    print(f"{pipeline}\n")

    print("Ingesting sample documents...")
    for title, content in sample_docs:
        n = pipeline.ingest_text(content, metadata={"filename": title})
        print(f"  + {title} ({n} chunks)")

    questions = [
        "What is the attention mechanism in Transformers?",
        "How does RAG reduce hallucination?",
        "What vector database should I use for local development?",
    ]

    print(f"\nRunning {len(questions)} queries...\n")
    evaluator = RAGEvaluator(embedder=pipeline.embedder)

    results = []
    for question in questions:
        result = pipeline.query(question)
        result.pretty_print()
        results.append(result)

    summary = evaluator.evaluate_batch(results)
    print("Evaluation Summary:")
    print(summary)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG Pipeline CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ingest
    p_ingest = subparsers.add_parser("ingest", help="Index documents")
    p_ingest.add_argument("--dir", type=Path, help="Directory of .txt/.md files")
    p_ingest.add_argument("--file", type=Path, nargs="+", help="Individual files")
    p_ingest.add_argument("--embedding-backend", default="auto", choices=["auto", "local", "openai", "mock"])
    p_ingest.set_defaults(func=cmd_ingest)

    # query
    p_query = subparsers.add_parser("query", help="Query the index")
    p_query.add_argument("--question", required=True, help="Your question")
    p_query.add_argument("--top-k", type=int, default=5)
    p_query.add_argument("--eval", action="store_true", help="Show evaluation metrics")
    p_query.set_defaults(func=cmd_query)

    # run (one-shot)
    p_run = subparsers.add_parser("run", help="Ingest + query in one step")
    p_run.add_argument("--dir", type=Path, help="Document directory")
    p_run.add_argument("--file", type=Path, nargs="+")
    p_run.add_argument("--question", required=True)
    p_run.add_argument("--top-k", type=int, default=5)
    p_run.add_argument("--no-mmr", action="store_true", help="Disable MMR reranking")
    p_run.add_argument("--embedding-backend", default="auto", choices=["auto", "local", "openai", "mock"])
    p_run.add_argument("--generator-backend", default="auto", choices=["auto", "openai", "anthropic", "mock"])
    p_run.set_defaults(func=cmd_run)

    # demo
    p_demo = subparsers.add_parser("demo", help="Run the self-contained demo")
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
