"""API route definitions."""

from fastapi import APIRouter, UploadFile, File, HTTPException
from sse_starlette.sse import EventSourceResponse

from docquery import __version__
from docquery.api.schemas import (
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    EvalRequest,
    EvalResponse,
    HealthResponse,
)
from docquery.ingestion.pipeline import IngestionPipeline
from docquery.retrieval.embeddings import EmbeddingService
from docquery.retrieval.vectorstore import VectorStore
from docquery.retrieval.retriever import Retriever
from docquery.generation.chain import RAGChain
from docquery.generation.streaming import StreamingRAGChain
from docquery.evaluation.metrics import RAGEvaluator

router = APIRouter()

# Shared service instances (initialized once, reused across requests)
_embedding_service = EmbeddingService()
_vector_store = VectorStore()
_retriever = Retriever(_embedding_service, _vector_store)
_pipeline = IngestionPipeline(_embedding_service, _vector_store)
_chain = RAGChain(_retriever)
_streaming_chain = StreamingRAGChain(_retriever)
_evaluator = RAGEvaluator()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check with document count."""
    return HealthResponse(
        status="healthy",
        version=__version__,
        documents_count=_vector_store.count(),
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_text(request: IngestRequest):
    """Ingest a text document: chunk, embed, and store."""
    result = await _pipeline.ingest_text(
        content=request.content,
        filename=request.filename,
        chunk_strategy=request.chunk_strategy,
    )
    return IngestResponse(
        document_id=result["document_id"],
        filename=result["filename"],
        num_chunks=result["num_chunks"],
        message=f"Ingested {result['num_chunks']} chunks from {result['filename']}",
    )


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    """Ingest an uploaded file (PDF, text, markdown)."""
    content = await file.read()
    try:
        text_content = content.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be UTF-8 text, markdown, or PDF")

    result = await _pipeline.ingest_text(
        content=text_content,
        filename=file.filename or "uploaded_file.txt",
    )
    return IngestResponse(
        document_id=result["document_id"],
        filename=result["filename"],
        num_chunks=result["num_chunks"],
        message=f"Ingested {result['num_chunks']} chunks from {result['filename']}",
    )


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Query the knowledge base and get an answer with cited sources."""
    return await _chain.query(
        question=request.question,
        max_sources=request.max_sources,
        conversation_id=request.conversation_id,
    )


@router.post("/query/stream")
async def query_stream(request: QueryRequest):
    """Stream a RAG response via Server-Sent Events."""

    async def event_generator():
        async for event_data in _streaming_chain.stream_query(
            question=request.question,
            max_sources=request.max_sources,
        ):
            yield {"data": event_data}

    return EventSourceResponse(event_generator())


@router.post("/evaluate", response_model=EvalResponse)
async def evaluate(request: EvalRequest):
    """Evaluate a RAG response for relevance and faithfulness."""
    result = await _evaluator.evaluate(
        question=request.question,
        answer=request.answer,
        sources=request.sources,
    )
    return EvalResponse(**result)
