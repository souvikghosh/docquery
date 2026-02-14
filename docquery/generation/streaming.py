"""Server-Sent Events streaming for RAG responses."""

import json
from collections.abc import AsyncGenerator

import anthropic

from docquery.config import settings
from docquery.retrieval.retriever import Retriever, RetrievedChunk
from docquery.generation.prompts import RAG_SYSTEM_PROMPT, build_rag_prompt


class StreamingRAGChain:
    """RAG chain that streams the generated answer via SSE."""

    def __init__(self, retriever: Retriever, api_key: str | None = None):
        self.retriever = retriever
        self.api_key = api_key or settings.anthropic_api_key
        self._client: anthropic.Anthropic | None = None

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client

    async def stream_query(
        self,
        question: str,
        max_sources: int = 5,
    ) -> AsyncGenerator[str, None]:
        """Stream the RAG response as SSE events.

        Yields JSON-encoded SSE data strings:
        - {"type": "sources", "data": [...]}   — retrieved sources
        - {"type": "token", "data": "..."}     — streamed answer tokens
        - {"type": "done"}                     — generation complete
        """
        # Retrieve relevant chunks
        chunks = await self.retriever.retrieve(question, max_results=max_sources)

        # Emit sources first
        sources_data = [
            {
                "chunk_id": c.chunk_id,
                "filename": c.filename,
                "text": c.text[:300],
                "relevance_score": c.relevance_score,
            }
            for c in chunks
        ]
        yield json.dumps({"type": "sources", "data": sources_data})

        # Build prompt and stream generation
        messages = build_rag_prompt(question, chunks)

        with self.client.messages.stream(
            model=settings.generation_model,
            max_tokens=2048,
            system=RAG_SYSTEM_PROMPT,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                yield json.dumps({"type": "token", "data": text})

        yield json.dumps({"type": "done"})
