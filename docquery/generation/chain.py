"""RAG chain — orchestrates retrieval, augmentation, and generation."""

import uuid

import anthropic

from docquery.config import settings
from docquery.retrieval.retriever import Retriever, RetrievedChunk
from docquery.generation.prompts import RAG_SYSTEM_PROMPT, build_rag_prompt
from docquery.api.schemas import SourceCitation, QueryResponse


# In-memory conversation store (swap for Redis/DB in production)
_conversations: dict[str, list[dict]] = {}


class RAGChain:
    """End-to-end RAG: retrieve context → build prompt → generate answer."""

    def __init__(self, retriever: Retriever, api_key: str | None = None):
        self.retriever = retriever
        self.api_key = api_key or settings.anthropic_api_key
        self._client: anthropic.Anthropic | None = None

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client

    async def query(
        self,
        question: str,
        max_sources: int = 5,
        conversation_id: str | None = None,
    ) -> QueryResponse:
        """Execute the full RAG pipeline for a question.

        1. Retrieve relevant chunks
        2. Build augmented prompt with sources
        3. Generate answer via Claude
        4. Return answer with source citations
        """
        # Retrieve relevant chunks
        chunks = await self.retriever.retrieve(question, max_results=max_sources)

        # Get conversation history if this is a follow-up
        conversation_id = conversation_id or str(uuid.uuid4())
        history = _conversations.get(conversation_id)

        # Build the augmented prompt
        messages = build_rag_prompt(question, chunks, history=history)

        # Generate answer
        response = self.client.messages.create(
            model=settings.generation_model,
            max_tokens=2048,
            system=RAG_SYSTEM_PROMPT,
            messages=messages,
        )
        answer = response.content[0].text

        # Store conversation turn
        if conversation_id not in _conversations:
            _conversations[conversation_id] = []
        _conversations[conversation_id].append({"role": "user", "content": question})
        _conversations[conversation_id].append({"role": "assistant", "content": answer})

        # Build source citations
        sources = self._build_citations(chunks)

        return QueryResponse(
            answer=answer,
            sources=sources,
            conversation_id=conversation_id,
        )

    def _build_citations(self, chunks: list[RetrievedChunk]) -> list[SourceCitation]:
        """Convert retrieved chunks to source citations."""
        return [
            SourceCitation(
                chunk_id=chunk.chunk_id,
                filename=chunk.filename,
                text=chunk.text[:300],  # truncate for response brevity
                relevance_score=chunk.relevance_score,
            )
            for chunk in chunks
        ]
