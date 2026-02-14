"""Tests for the RAG chain (mocked — no API calls)."""

from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from docquery.generation.chain import RAGChain
from docquery.retrieval.retriever import RetrievedChunk


@pytest.fixture
def mock_chunks():
    return [
        RetrievedChunk(
            chunk_id="doc1_0",
            text="Python is a programming language.",
            filename="python.md",
            relevance_score=0.95,
            metadata={"filename": "python.md"},
        ),
        RetrievedChunk(
            chunk_id="doc2_0",
            text="Python was created by Guido van Rossum.",
            filename="history.md",
            relevance_score=0.85,
            metadata={"filename": "history.md"},
        ),
    ]


@pytest.fixture
def mock_retriever(mock_chunks):
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=mock_chunks)
    return retriever


@pytest.fixture
def chain(mock_retriever):
    with patch("docquery.generation.chain.RAGChain.client") as mock_client:
        # Mock the Anthropic API response
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Python is a programming language created by Guido van Rossum [Source 1, Source 2].")]
        mock_client.messages.create.return_value = mock_response

        chain = RAGChain(mock_retriever, api_key="test-key")
        chain._client = mock_client
        yield chain


class TestRAGChain:
    @pytest.mark.asyncio
    async def test_query_returns_response(self, chain):
        response = await chain.query("What is Python?")
        assert response.answer
        assert len(response.sources) == 2
        assert response.conversation_id

    @pytest.mark.asyncio
    async def test_sources_have_citations(self, chain):
        response = await chain.query("What is Python?")
        for source in response.sources:
            assert source.chunk_id
            assert source.filename
            assert source.relevance_score > 0

    @pytest.mark.asyncio
    async def test_conversation_id_preserved(self, chain):
        response = await chain.query("What is Python?", conversation_id="test-conv-123")
        assert response.conversation_id == "test-conv-123"

    @pytest.mark.asyncio
    async def test_max_sources_passed_to_retriever(self, chain, mock_retriever):
        await chain.query("question", max_sources=3)
        mock_retriever.retrieve.assert_called_once_with("question", max_results=3)
