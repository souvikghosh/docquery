"""Tests for document chunking strategies."""

from docquery.ingestion.chunker import chunk_fixed_size, chunk_semantic, chunk_text


class TestFixedSizeChunking:
    def test_empty_text_returns_no_chunks(self):
        assert chunk_fixed_size("", chunk_size=100, chunk_overlap=10) == []
        assert chunk_fixed_size("   ", chunk_size=100, chunk_overlap=10) == []

    def test_short_text_returns_single_chunk(self):
        text = "Hello world."
        chunks = chunk_fixed_size(text, chunk_size=100, chunk_overlap=10)
        assert len(chunks) == 1
        assert chunks[0].text == "Hello world."
        assert chunks[0].chunk_index == 0

    def test_text_splits_into_multiple_chunks(self):
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        chunks = chunk_fixed_size(text, chunk_size=30, chunk_overlap=5)
        assert len(chunks) > 1
        # All text should be covered
        combined = " ".join(c.text for c in chunks)
        assert "First" in combined
        assert "Fourth" in combined

    def test_chunk_indices_are_sequential(self):
        text = "A " * 500
        chunks = chunk_fixed_size(text, chunk_size=50, chunk_overlap=10)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_sentence_boundary_splitting(self):
        text = "This is sentence one. This is sentence two. This is sentence three."
        chunks = chunk_fixed_size(text, chunk_size=45, chunk_overlap=5)
        # Should prefer breaking at ". " boundaries
        for chunk in chunks:
            # Chunks should not start or end mid-word (when possible)
            assert chunk.text == chunk.text.strip()


class TestSemanticChunking:
    def test_empty_text_returns_no_chunks(self):
        assert chunk_semantic("", max_chunk_size=100) == []

    def test_single_paragraph(self):
        text = "This is a single paragraph with no breaks."
        chunks = chunk_semantic(text, max_chunk_size=200)
        assert len(chunks) == 1
        assert chunks[0].text == text

    def test_paragraphs_merged_when_small(self):
        text = "Short para one.\n\nShort para two.\n\nShort para three."
        chunks = chunk_semantic(text, max_chunk_size=200)
        assert len(chunks) == 1  # all fit in one chunk

    def test_paragraphs_split_when_large(self):
        text = "A" * 100 + "\n\n" + "B" * 100 + "\n\n" + "C" * 100
        chunks = chunk_semantic(text, max_chunk_size=150)
        assert len(chunks) >= 2


class TestChunkTextDispatch:
    def test_fixed_strategy(self):
        chunks = chunk_text("Hello world. Foo bar.", strategy="fixed", chunk_size=50, chunk_overlap=5)
        assert len(chunks) >= 1

    def test_semantic_strategy(self):
        chunks = chunk_text("Para one.\n\nPara two.", strategy="semantic", max_chunk_size=200)
        assert len(chunks) >= 1

    def test_unknown_strategy_raises(self):
        import pytest
        with pytest.raises(ValueError, match="Unknown chunking strategy"):
            chunk_text("text", strategy="nonexistent")
