"""Tests for document ingestion and chunking."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag.document_processor import Document, DocumentProcessor


class TestDocument:
    def test_auto_id_generation(self):
        doc = Document(content="Hello world")
        assert doc.doc_id
        assert len(doc.doc_id) > 0

    def test_explicit_id(self):
        doc = Document(content="Hello", doc_id="custom-id")
        assert doc.doc_id == "custom-id"

    def test_same_content_same_id(self):
        d1 = Document(content="Consistent content")
        d2 = Document(content="Consistent content")
        assert d1.doc_id == d2.doc_id


class TestDocumentProcessor:
    def setup_method(self):
        self.processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)

    def test_load_text_basic(self):
        text = "This is a simple test document with some content."
        docs = self.processor.load_text(text)
        assert len(docs) >= 1
        # All content should be present (possibly split across chunks)
        combined = " ".join(d.content for d in docs)
        # Check key words are present
        assert "simple" in combined
        assert "document" in combined

    def test_load_text_long_content_creates_multiple_chunks(self):
        # Generate text longer than chunk_size
        text = ("word " * 50 + "\n\n") * 5  # ~500 chars
        docs = self.processor.load_text(text)
        assert len(docs) > 1

    def test_chunk_overlap_present(self):
        """Overlap means the tail of chunk N appears at the start of chunk N+1."""
        processor = DocumentProcessor(chunk_size=50, chunk_overlap=20)
        text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron"
        docs = processor.load_text(text)
        if len(docs) > 1:
            # Some overlap should exist
            tail = docs[0].content.split()[-2:]
            head = docs[1].content.split()[:5]
            # At least one word from the end of chunk 0 should appear early in chunk 1
            overlap_found = any(word in head for word in tail)
            assert overlap_found

    def test_metadata_is_preserved(self):
        meta = {"source": "test", "author": "tester"}
        docs = self.processor.load_text("Hello world", metadata=meta)
        for doc in docs:
            assert doc.metadata["source"] == "test"
            assert doc.metadata["author"] == "tester"
            assert "chunk_index" in doc.metadata

    def test_load_file(self, tmp_path):
        test_file = tmp_path / "test.txt"
        test_file.write_text("This is a test file.\nWith multiple lines.\n")
        docs = self.processor.load_file(test_file)
        assert len(docs) >= 1
        assert docs[0].metadata["filename"] == "test.txt"

    def test_load_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            self.processor.load_file("/nonexistent/path/file.txt")

    def test_load_directory(self, tmp_path):
        (tmp_path / "doc1.txt").write_text("Document one content here.")
        (tmp_path / "doc2.md").write_text("# Doc Two\n\nMarkdown content.")
        docs = self.processor.load_directory(tmp_path)
        sources = [d.metadata["filename"] for d in docs]
        assert any("doc1.txt" in s for s in sources)
        assert any("doc2.md" in s for s in sources)

    def test_clean_text_collapses_newlines(self):
        text = "paragraph one\n\n\n\n\nparagraph two"
        cleaned = DocumentProcessor._clean_text(text)
        assert "\n\n\n" not in cleaned
        assert "paragraph one" in cleaned
        assert "paragraph two" in cleaned

    def test_empty_text_returns_empty_list(self):
        docs = self.processor.load_text("   \n\n   ")
        assert docs == []
