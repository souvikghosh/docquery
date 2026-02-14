"""Embedding generation using Anthropic's Voyage embeddings via the API."""

import anthropic

from docquery.config import settings


class EmbeddingService:
    """Generate text embeddings using the Anthropic/Voyage API."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or settings.anthropic_api_key
        self.model = model or settings.embedding_model
        self._client: anthropic.Anthropic | None = None

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts.

        Uses Voyage embeddings via the Anthropic API. Batches automatically
        for efficiency.
        """
        if not texts:
            return []

        # Voyage API supports batches of up to 128 texts
        all_embeddings: list[list[float]] = []
        batch_size = 128

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    async def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a single query text."""
        embeddings = await self.embed_texts([query])
        return embeddings[0]
