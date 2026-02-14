"""Prompt templates for RAG generation."""

RAG_SYSTEM_PROMPT = """You are a helpful document Q&A assistant. Answer questions based ONLY on the provided source documents. Follow these rules:

1. Only use information from the provided sources to answer questions.
2. If the sources don't contain enough information to answer, say so clearly.
3. Cite your sources by referencing the filename and chunk number.
4. Be concise and direct in your answers.
5. If multiple sources provide relevant information, synthesize them."""

RAG_USER_TEMPLATE = """Here are the relevant source documents:

{sources}

---

Question: {question}

Provide a clear, cited answer based on the sources above."""

RAG_FOLLOWUP_TEMPLATE = """Here are the relevant source documents:

{sources}

---

Previous conversation:
{history}

---

Follow-up question: {question}

Provide a clear, cited answer based on the sources above and conversation context."""


def format_sources(chunks: list) -> str:
    """Format retrieved chunks into a numbered source block for the prompt."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"[Source {i} — {chunk.filename}]\n{chunk.text}")
    return "\n\n".join(parts)


def build_rag_prompt(
    question: str,
    chunks: list,
    history: list[dict] | None = None,
) -> list[dict]:
    """Build the full message list for the RAG generation call.

    Returns a list of messages suitable for the Anthropic API.
    """
    sources_text = format_sources(chunks)

    if history:
        history_text = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in history
        )
        user_content = RAG_FOLLOWUP_TEMPLATE.format(
            sources=sources_text,
            history=history_text,
            question=question,
        )
    else:
        user_content = RAG_USER_TEMPLATE.format(
            sources=sources_text,
            question=question,
        )

    return [{"role": "user", "content": user_content}]
