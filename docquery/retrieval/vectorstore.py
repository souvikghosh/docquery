"""ChromaDB vector store interface."""

import chromadb

from docquery.config import settings


class VectorStore:
    """Wrapper around ChromaDB for document chunk storage and retrieval."""

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str = "documents",
    ):
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self._client: chromadb.ClientAPI | None = None
        self._collection_name = collection_name
        self._collection: chromadb.Collection | None = None

    @property
    def client(self) -> chromadb.ClientAPI:
        if self._client is None:
            self._client = chromadb.PersistentClient(path=self.persist_dir)
        return self._client

    @property
    def collection(self) -> chromadb.Collection:
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def add(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict] | None = None,
    ) -> None:
        """Add document chunks with their embeddings to the store."""
        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query(
        self,
        query_embedding: list[float],
        n_results: int | None = None,
    ) -> dict:
        """Query the vector store for similar chunks.

        Returns a dict with keys: ids, documents, metadatas, distances.
        """
        n_results = n_results or settings.max_retrieval_results
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        return results

    def count(self) -> int:
        """Return the total number of stored chunks."""
        return self.collection.count()

    def reset(self) -> None:
        """Delete all data in the collection."""
        self.client.delete_collection(self._collection_name)
        self._collection = None
