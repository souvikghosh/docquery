"""Tests for retrieval logic (mocked — no API calls)."""

from unittest.mock import AsyncMock, MagicMock
import pytest

from docquery.retrieval.retriever import Retriever, RetrievedChunk


@pytest.fixture
def mock_embedding_service():
    service = MagicMock()
    service.embed_query = AsyncMock(return_value=[0.1, 0.2, 0.3])
    return service


@pytest.fixture
def mock_vector_store():
    store = MagicMock()
    store.query.return_value = {
        "ids": [["chunk_1", "chunk_2"]],
        "documents": [["Document about Python.", "Document about testing."]],
        "metadatas": [[
            {"filename": "python.md", "chunk_index": 0},
            {"filename": "testing.md", "chunk_index": 1},
        ]],
        "distances": [[0.2, 0.6]],
    }
    return store


@pytest.fixture
def retriever(mock_embedding_service, mock_vector_store):
    return Retriever(mock_embedding_service, mock_vector_store)


class TestRetriever:
    @pytest.mark.asyncio
    async def test_retrieve_returns_chunks(self, retriever):
        chunks = await retriever.retrieve("What is Python?", max_results=2)
        assert len(chunks) == 2
        assert all(isinstance(c, RetrievedChunk) for c in chunks)

    @pytest.mark.asyncio
    async def test_chunks_sorted_by_relevance(self, retriever):
        chunks = await retriever.retrieve("What is Python?")
        scores = [c.relevance_score for c in chunks]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.asyncio
    async def test_distance_to_relevance_conversion(self, retriever):
        chunks = await retriever.retrieve("query")
        # distance 0.2 → relevance 0.9, distance 0.6 → relevance 0.7
        assert chunks[0].relevance_score == 0.9
        assert chunks[1].relevance_score == 0.7

    @pytest.mark.asyncio
    async def test_metadata_preserved(self, retriever):
        chunks = await retriever.retrieve("query")
        filenames = {c.filename for c in chunks}
        assert "python.md" in filenames
        assert "testing.md" in filenames

    @pytest.mark.asyncio
    async def test_empty_results(self, mock_embedding_service):
        empty_store = MagicMock()
        empty_store.query.return_value = {
            "ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]],
        }
        retriever = Retriever(mock_embedding_service, empty_store)
        chunks = await retriever.retrieve("query")
        assert chunks == []
