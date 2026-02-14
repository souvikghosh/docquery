"""RAG evaluation metrics — relevance and faithfulness scoring."""

import anthropic

from docquery.config import settings
from docquery.api.schemas import SourceCitation


RELEVANCE_PROMPT = """Rate how relevant the following sources are to the question on a scale of 0 to 1.

Question: {question}

Sources:
{sources}

Respond with ONLY a JSON object: {{"score": <float>, "reasoning": "<brief explanation>"}}"""

FAITHFULNESS_PROMPT = """Rate how faithfully the answer is grounded in the provided sources on a scale of 0 to 1.
A score of 1 means every claim in the answer can be traced to the sources.
A score of 0 means the answer makes claims not supported by the sources.

Sources:
{sources}

Answer: {answer}

Respond with ONLY a JSON object: {{"score": <float>, "reasoning": "<brief explanation>"}}"""


class RAGEvaluator:
    """Evaluate RAG responses for relevance and faithfulness using LLM-as-judge."""

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or settings.anthropic_api_key
        self._client: anthropic.Anthropic | None = None

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client

    async def evaluate(
        self,
        question: str,
        answer: str,
        sources: list[SourceCitation],
    ) -> dict:
        """Evaluate a RAG response for relevance and faithfulness.

        Returns dict with relevance_score, faithfulness_score, and details.
        """
        sources_text = "\n\n".join(
            f"[{s.filename}]: {s.text}" for s in sources
        )

        relevance = await self._score(
            RELEVANCE_PROMPT.format(question=question, sources=sources_text)
        )
        faithfulness = await self._score(
            FAITHFULNESS_PROMPT.format(sources=sources_text, answer=answer)
        )

        return {
            "relevance_score": relevance["score"],
            "faithfulness_score": faithfulness["score"],
            "details": (
                f"Relevance: {relevance['reasoning']} | "
                f"Faithfulness: {faithfulness['reasoning']}"
            ),
        }

    async def _score(self, prompt: str) -> dict:
        """Call Claude to get an evaluation score."""
        import json

        response = self.client.messages.create(
            model=settings.generation_model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"score": 0.0, "reasoning": f"Failed to parse evaluation: {text[:100]}"}
