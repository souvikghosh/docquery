"""Ingestion pipeline — orchestrates loading, chunking, embedding, and storage."""

import uuid

from docquery.ingestion.loader import LoadedDocument, load_from_string
from docquery.ingestion.chunker import chunk_text
from docquery.retrieval.embeddings import EmbeddingService
from docquery.retrieval.vectorstore import VectorStore


class IngestionPipeline:
    """End-to-end document ingestion: load → chunk → embed → store."""

    def __init__(self, embedding_service: EmbeddingService, vector_store: VectorStore):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    async def ingest_text(
        self,
        content: str,
        filename: str,
        chunk_strategy: str = "fixed",
    ) -> dict:
        """Ingest raw text content into the vector store.

        Returns metadata about the ingestion: document_id, num_chunks.
        """
        document = load_from_string(content, filename)
        return await self._process_document(document, chunk_strategy)

    async def ingest_document(
        self,
        document: LoadedDocument,
        chunk_strategy: str = "fixed",
    ) -> dict:
        """Ingest a pre-loaded document into the vector store."""
        return await self._process_document(document, chunk_strategy)

    async def _process_document(
        self,
        document: LoadedDocument,
        chunk_strategy: str,
    ) -> dict:
        """Core ingestion logic: chunk, embed, and store."""
        document_id = str(uuid.uuid4())

        # Chunk the document
        chunks = chunk_text(document.content, strategy=chunk_strategy)
        if not chunks:
            return {"document_id": document_id, "filename": document.filename, "num_chunks": 0}

        # Generate embeddings for all chunks
        texts = [chunk.text for chunk in chunks]
        embeddings = await self.embedding_service.embed_texts(texts)

        # Store in vector database with metadata
        ids = [f"{document_id}_{chunk.chunk_index}" for chunk in chunks]
        metadatas = [
            {
                "document_id": document_id,
                "filename": document.filename,
                "chunk_index": chunk.chunk_index,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
            }
            for chunk in chunks
        ]

        self.vector_store.add(
            ids=ids,
            texts=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return {
            "document_id": document_id,
            "filename": document.filename,
            "num_chunks": len(chunks),
        }
