"""Demo script showing how to use docquery programmatically.

This example demonstrates the core RAG pipeline:
1. Ingest documents into the vector store
2. Query for answers with cited sources
3. Evaluate response quality

Requires ANTHROPIC_API_KEY in environment or .env file.
"""

import asyncio
import httpx

BASE_URL = "http://localhost:8000/api/v1"


async def main():
    async with httpx.AsyncClient() as client:
        # 1. Check health
        resp = await client.get(f"{BASE_URL}/health")
        print(f"Health: {resp.json()}")

        # 2. Ingest a sample document
        sample_doc = """
        Python is a high-level, general-purpose programming language. Its design philosophy
        emphasizes code readability with the use of significant indentation. Python is
        dynamically typed and garbage-collected. It supports multiple programming paradigms,
        including structured, object-oriented, and functional programming.

        Python was conceived in the late 1980s by Guido van Rossum at Centrum Wiskunde &
        Informatica (CWI) in the Netherlands. Its first release was in 1991. Python 2.0 was
        released in 2000, and Python 3.0 in 2008. Python consistently ranks as one of the
        most popular programming languages.
        """

        resp = await client.post(f"{BASE_URL}/ingest", json={
            "content": sample_doc,
            "filename": "python_overview.md",
            "chunk_strategy": "semantic",
        })
        print(f"\nIngested: {resp.json()}")

        # 3. Query the knowledge base
        resp = await client.post(f"{BASE_URL}/query", json={
            "question": "When was Python created and by whom?",
            "max_sources": 3,
        })
        result = resp.json()
        print(f"\nAnswer: {result['answer']}")
        print(f"Sources: {len(result['sources'])} cited")
        for source in result["sources"]:
            print(f"  - {source['filename']} (relevance: {source['relevance_score']})")

        # 4. Follow-up question using conversation memory
        resp = await client.post(f"{BASE_URL}/query", json={
            "question": "What programming paradigms does it support?",
            "conversation_id": result["conversation_id"],
        })
        followup = resp.json()
        print(f"\nFollow-up answer: {followup['answer']}")


if __name__ == "__main__":
    asyncio.run(main())
