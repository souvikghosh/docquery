"""Tests for API endpoints (mocked — no API calls)."""

from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """Create a test client with mocked dependencies."""
    with patch("docquery.api.routes._vector_store") as mock_store, \
         patch("docquery.api.routes._pipeline") as mock_pipeline, \
         patch("docquery.api.routes._chain") as mock_chain:

        mock_store.count.return_value = 42

        mock_pipeline.ingest_text = AsyncMock(return_value={
            "document_id": "test-doc-id",
            "filename": "test.txt",
            "num_chunks": 5,
        })

        mock_chain.query = AsyncMock(return_value=MagicMock(
            answer="Test answer",
            sources=[],
            conversation_id="test-conv",
            model_dump=lambda: {
                "answer": "Test answer",
                "sources": [],
                "conversation_id": "test-conv",
            },
        ))

        from docquery.main import app
        yield TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert data["documents_count"] == 42


class TestIngestEndpoint:
    def test_ingest_text(self, client):
        response = client.post("/api/v1/ingest", json={
            "content": "This is a test document.",
            "filename": "test.txt",
        })
        assert response.status_code == 200
        data = response.json()
        assert data["document_id"] == "test-doc-id"
        assert data["num_chunks"] == 5


class TestQueryEndpoint:
    def test_query(self, client):
        response = client.post("/api/v1/query", json={
            "question": "What is this about?",
        })
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert "conversation_id" in data
