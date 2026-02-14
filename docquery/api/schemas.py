"""Request and response models for the API."""

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    """Request to ingest a text document."""
    content: str = Field(..., description="Raw text content to ingest")
    filename: str = Field(..., description="Source filename for citation")
    chunk_strategy: str = Field(default="fixed", description="Chunking strategy: 'fixed' or 'semantic'")


class IngestResponse(BaseModel):
    """Response after document ingestion."""
    document_id: str
    filename: str
    num_chunks: int
    message: str


class SourceCitation(BaseModel):
    """A cited source chunk with relevance score."""
    chunk_id: str
    filename: str
    text: str
    relevance_score: float


class QueryRequest(BaseModel):
    """Request to query the knowledge base."""
    question: str = Field(..., description="Natural language question")
    max_sources: int = Field(default=5, ge=1, le=20)
    conversation_id: str | None = Field(default=None, description="ID for follow-up questions")


class QueryResponse(BaseModel):
    """Response with answer and cited sources."""
    answer: str
    sources: list[SourceCitation]
    conversation_id: str


class EvalRequest(BaseModel):
    """Request to evaluate a RAG response."""
    question: str
    answer: str
    sources: list[SourceCitation]


class EvalResponse(BaseModel):
    """Evaluation metrics for a RAG response."""
    relevance_score: float = Field(..., description="How relevant the sources are to the question (0-1)")
    faithfulness_score: float = Field(..., description="How grounded the answer is in sources (0-1)")
    details: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    documents_count: int
