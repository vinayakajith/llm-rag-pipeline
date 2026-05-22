"""
Document ingestion and chunking module.

Handles loading documents from various sources and splitting them
into appropriately-sized chunks for embedding and retrieval.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


@dataclass
class Document:
    """A chunk of text with associated metadata."""

    content: str
    metadata: dict = field(default_factory=dict)
    doc_id: str = ""

    def __post_init__(self):
        if not self.doc_id:
            # Generate a simple ID from content hash
            self.doc_id = str(abs(hash(self.content)))[:12]

    def __repr__(self) -> str:
        preview = self.content[:80].replace("\n", " ")
        return f"Document(id={self.doc_id}, content='{preview}...', metadata={self.metadata})"


class DocumentProcessor:
    """
    Loads and chunks documents for the RAG pipeline.

    Supports plain text (.txt), markdown (.md), and raw strings.
    Chunking uses a sliding window with configurable size and overlap,
    which preserves context across chunk boundaries — a common trick
    to avoid cutting a sentence in half and losing its meaning.

    Args:
        chunk_size: Target token/character count per chunk.
        chunk_overlap: Number of characters shared between adjacent chunks.
        separators: Ordered list of separators to split on (tries each in order).
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separators: list[str] | None = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def load_file(self, path: str | Path) -> list[Document]:
        """Load a single file and return its chunks as Documents."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        text = path.read_text(encoding="utf-8", errors="replace")
        metadata = {
            "source": str(path),
            "filename": path.name,
            "file_type": path.suffix.lstrip("."),
        }
        return self._chunk_text(text, metadata)

    def load_directory(self, directory: str | Path, glob: str = "**/*.{txt,md}") -> list[Document]:
        """Recursively load all matching files from a directory."""
        directory = Path(directory)
        docs: list[Document] = []
        for ext in ("txt", "md"):
            for file_path in directory.rglob(f"*.{ext}"):
                docs.extend(self.load_file(file_path))
        return docs

    def load_text(self, text: str, metadata: dict | None = None) -> list[Document]:
        """Chunk a raw string directly."""
        return self._chunk_text(text, metadata or {})

    # ------------------------------------------------------------------ #
    # Chunking logic                                                       #
    # ------------------------------------------------------------------ #

    def _chunk_text(self, text: str, metadata: dict) -> list[Document]:
        """
        Recursively split text using the separator hierarchy.

        The strategy: try to split on double-newlines first (paragraph
        boundaries), fall back to single newlines, then sentence endings,
        then spaces, then characters. This keeps semantically related
        sentences together whenever possible.
        """
        text = self._clean_text(text)
        chunks = self._split_recursive(text, self.separators)
        merged = self._merge_chunks(chunks)

        documents = []
        for i, chunk in enumerate(merged):
            if chunk.strip():
                doc_meta = {**metadata, "chunk_index": i, "total_chunks": len(merged)}
                documents.append(Document(content=chunk.strip(), metadata=doc_meta))

        return documents

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text, trying each separator in order."""
        if not separators:
            # Base case: split by characters
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return list(text)

        parts = text.split(sep)
        chunks: list[str] = []

        for part in parts:
            if len(part) <= self.chunk_size:
                chunks.append(part)
            else:
                # This part is still too big; recurse with the next separator
                sub_chunks = self._split_recursive(part, remaining_seps)
                chunks.extend(sub_chunks)

        return [c for c in chunks if c.strip()]

    def _merge_chunks(self, splits: list[str]) -> list[str]:
        """
        Merge small splits into chunks of ~chunk_size with overlap.

        This is where the sliding window happens: after merging,
        the last `chunk_overlap` characters of each chunk are prepended
        to the next one so the LLM sees context from the previous chunk.
        """
        merged: list[str] = []
        current = ""

        for split in splits:
            if len(current) + len(split) + 1 <= self.chunk_size:
                current = (current + " " + split).strip() if current else split
            else:
                if current:
                    merged.append(current)
                    # Overlap: carry forward the tail of the last chunk
                    overlap_start = max(0, len(current) - self.chunk_overlap)
                    current = current[overlap_start:] + " " + split
                else:
                    current = split

        if current.strip():
            merged.append(current.strip())

        return merged

    @staticmethod
    def _clean_text(text: str) -> str:
        """Normalize whitespace while preserving paragraph structure."""
        # Collapse runs of 3+ newlines to 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Strip trailing whitespace from each line
        text = "\n".join(line.rstrip() for line in text.splitlines())
        return text.strip()
