"""Retrieval logic — query vector store and rerank results."""

from dataclasses import dataclass

from docquery.retrieval.embeddings import EmbeddingService
from docquery.retrieval.vectorstore import VectorStore


@dataclass
class RetrievedChunk:
    """A chunk retrieved from the vector store with relevance metadata."""
    chunk_id: str
    text: str
    filename: str
    relevance_score: float
    metadata: dict


class Retriever:
    """Retrieve relevant document chunks for a query."""

    def __init__(self, embedding_service: EmbeddingService, vector_store: VectorStore):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    async def retrieve(self, query: str, max_results: int = 5) -> list[RetrievedChunk]:
        """Find the most relevant chunks for a natural language query.

        Steps:
        1. Embed the query
        2. Search the vector store
        3. Convert distances to relevance scores
        4. Return sorted results
        """
        query_embedding = await self.embedding_service.embed_query(query)

        results = self.vector_store.query(
            query_embedding=query_embedding,
            n_results=max_results,
        )

        chunks = []
        # ChromaDB returns lists nested in outer lists (one per query)
        ids = results["ids"][0] if results["ids"] else []
        documents = results["documents"][0] if results["documents"] else []
        metadatas = results["metadatas"][0] if results["metadatas"] else []
        distances = results["distances"][0] if results["distances"] else []

        for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            # ChromaDB cosine distance is in [0, 2]; convert to similarity in [0, 1]
            relevance_score = 1.0 - (distance / 2.0)
            chunks.append(RetrievedChunk(
                chunk_id=chunk_id,
                text=text,
                filename=metadata.get("filename", "unknown"),
                relevance_score=round(relevance_score, 4),
                metadata=metadata,
            ))

        # Sort by relevance (highest first)
        chunks.sort(key=lambda c: c.relevance_score, reverse=True)
        return chunks
