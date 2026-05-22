# llm-rag-pipeline

A production-quality **Retrieval-Augmented Generation (RAG)** pipeline in Python.
Pluggable backends for embeddings and generation — runs fully offline with no API keys.

```
python cli.py demo
```

---

## Architecture

```
                        ┌─────────────────────────────────────────────────────┐
                        │                  INDEXING (offline)                 │
                        │                                                     │
  Documents ──► DocumentProcessor ──► EmbeddingModel ──► VectorStore         │
  (.txt, .md)   (chunk + overlap)     (local / OpenAI     (FAISS / numpy)    │
                                        / mock)                               │
                        └─────────────────────────────────────────────────────┘

                        ┌─────────────────────────────────────────────────────┐
                        │                  QUERYING (online)                  │
                        │                                                     │
  User Query ──► EmbeddingModel ──► Retriever ──► Generator ──► Answer       │
                  (same model)       (top-k ANN    (GPT / Claude              │
                                      + MMR)        / mock)                   │
                        └─────────────────────────────────────────────────────┘

                        ┌─────────────────────────────────────────────────────┐
                        │                  EVALUATION                         │
                        │                                                     │
  QueryResult ──► RAGEvaluator ──► EvalResult                                │
                   (heuristic)      context_relevance                         │
                                    answer_faithfulness                       │
                                    answer_relevance                          │
                        └─────────────────────────────────────────────────────┘
```

---

## Features

- **Recursive chunking** with configurable size + overlap — paragraph → sentence → word fallback
- **Three embedding backends**: `sentence-transformers` (local), OpenAI `text-embedding-3-small`, or a hash-based mock for testing
- **Two vector store backends**: FAISS `IndexFlatIP` (fast cosine similarity) with automatic fallback to numpy brute-force
- **Index persistence**: save/load FAISS index + metadata to disk
- **MMR reranking** (Maximal Marginal Relevance) — reduces redundancy in retrieved chunks
- **Two LLM backends**: OpenAI (GPT-4o-mini default) and Anthropic (Claude 3 Haiku default)
- **Heuristic evaluator**: context relevance, answer faithfulness, answer relevance — inspired by [RAGAS](https://docs.ragas.io/)
- **Zero-config mode**: runs end-to-end with mock backends (no API keys, no downloads)

---

## Quickstart

```bash
git clone https://github.com/vinayakajith/llm-rag-pipeline.git
cd llm-rag-pipeline

python -m venv .venv && source .venv/bin/activate

# Option A: full local stack (downloads ~90MB model on first run)
pip install sentence-transformers faiss-cpu

# Option B: OpenAI embeddings + generation
pip install openai
export OPENAI_API_KEY=sk-...

# Option C: zero-dependency demo (mock backends, no downloads)
pip install numpy
```

### Run the demo

```bash
python cli.py demo
```

Example output:
```
RAG Pipeline Demo
==================================================
Building pipeline with auto-detected backends...
RAGPipeline(
  embedder=SentenceTransformerEmbedder(dim=384),
  store=VectorStore(backend=faiss, docs=0, dim=384),
  generator=OpenAIGenerator
)

Ingesting sample documents...
  + Introduction to Transformers (2 chunks)
  + Retrieval-Augmented Generation (3 chunks)
  + Vector Databases (2 chunks)
  + LLM Evaluation (2 chunks)

============================================================
Question: What is the attention mechanism in Transformers?
============================================================

Answer:
The attention mechanism computes relevance weights between all token pairs
simultaneously using Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V.
This allows the model to relate distant tokens without sequential processing.
According to [1], the sqrt(d_k) scaling prevents gradient saturation.

------------------------------------------------------------
Retrieved 3 chunks in 12ms
  [1] transformers.txt (score=0.891) — The Transformer architecture...
  [2] transformers.txt (score=0.843) — Multi-Head Attention computes h...
  [3] rag_overview.txt (score=0.412) — Step 1 — Indexing (offline)...

Generation: 847ms | Tokens: 312
============================================================

Evaluation Summary (n=3)
────────────────────────────────────────
  Context Relevance:   0.742
  Answer Faithfulness: 0.881
  Answer Relevance:    0.794
────────────────────────────────────────
  Overall Score:       0.806
```

### Ingest your own documents

```bash
# Index a directory
python cli.py ingest --dir ./data/sample_docs

# Query it
python cli.py query --question "What is cosine similarity?" --eval

# One-shot (ingest + query)
python cli.py run --dir ./my_docs --question "Summarize the key points"
```

---

## Project Structure

```
llm-rag-pipeline/
├── src/
│   └── rag/
│       ├── __init__.py
│       ├── document_processor.py   # chunking with recursive splitting + overlap
│       ├── embeddings.py           # SentenceTransformer / OpenAI / Mock backends
│       ├── vector_store.py         # FAISS IndexFlatIP + numpy fallback + persistence
│       ├── retriever.py            # top-k search + MMR reranking
│       ├── generator.py            # OpenAI / Anthropic / Mock LLM backends
│       ├── pipeline.py             # RAGPipeline orchestrator + QueryResult
│       └── evaluator.py            # RAGAS-inspired heuristic metrics
├── tests/
│   ├── test_document_processor.py
│   └── test_pipeline.py            # full integration tests with mock backends
├── data/
│   └── sample_docs/
│       ├── transformers.txt
│       └── rag_overview.txt
├── cli.py                          # CLI: ingest / query / run / demo
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## API

```python
from src.rag import RAGPipeline

# Auto-detects best available backends
pipeline = RAGPipeline.from_defaults()

# Ingest
pipeline.ingest_directory("./data/sample_docs")
pipeline.ingest_text("Custom text here", metadata={"source": "manual"})

# Query
result = pipeline.query("What is the attention mechanism?")
result.pretty_print()

# Evaluate
from src.rag.evaluator import RAGEvaluator
evaluator = RAGEvaluator(embedder=pipeline.embedder)
eval_result = evaluator.evaluate(result)
print(eval_result)
```

### Full control

```python
from src.rag import EmbeddingModel, VectorStore, Retriever, Generator, RAGPipeline
from src.rag.document_processor import DocumentProcessor

embedder = EmbeddingModel.create(backend="local", model_name="all-mpnet-base-v2")
store = VectorStore(dim=embedder.dimension, persist_dir="./.rag_index")
processor = DocumentProcessor(chunk_size=512, chunk_overlap=64)
retriever = Retriever(store, embedder, top_k=5, use_mmr=True, mmr_lambda=0.7)
generator = Generator.create(backend="openai", model="gpt-4o")

pipeline = RAGPipeline(processor, embedder, store, retriever, generator)
```

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

All tests use mock backends — no API keys or model downloads required.

---

## Design Decisions

**Why FAISS over ChromaDB?**
FAISS is a low-level index library (just vectors + ANN math) — no server, no ORM, minimal deps.
For a showcase project, understanding the underlying data structure is more impressive than
wrapping a managed DB. ChromaDB is the right call in production when you need metadata filtering.

**Why recursive splitting over sentence chunking?**
Sentence splitters (like spaCy) add a dependency and don't always produce better retrieval.
Recursive splitting — paragraph → sentence ending → space — is fast, zero-dep, and performs
well empirically for most document types.

**Why heuristic eval over RAGAS?**
RAGAS calls an LLM for every eval step (expensive for CI). The heuristics here give a fast
signal during development and demonstrate awareness of what good RAG eval looks like.
Swap in RAGAS for production: `pip install ragas`.

---

## Extending

| Goal | What to change |
|------|---------------|
| Add PDF ingestion | `document_processor.py` → add `load_pdf()` using `pypdf` |
| Use Pinecone/Weaviate | Implement `BaseVectorStore` protocol in `vector_store.py` |
| Add cross-encoder reranking | `retriever.py` → add `_cross_encoder_rerank()` |
| Stream LLM responses | `generator.py` → use `stream=True` in OpenAI client |
| Add chat history | `pipeline.py` → maintain `conversation_history` list |

---

## License

MIT
