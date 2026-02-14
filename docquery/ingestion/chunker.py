"""Text chunking strategies for document processing."""

from dataclasses import dataclass

from docquery.config import settings


@dataclass
class Chunk:
    """A text chunk with positional metadata."""
    text: str
    chunk_index: int
    start_char: int
    end_char: int


def chunk_fixed_size(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """Split text into fixed-size chunks with overlap.

    Splits on sentence boundaries when possible to avoid mid-sentence cuts.
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    if not text.strip():
        return []

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(text):
        end = start + chunk_size

        # If we're not at the end of the text, try to break at a sentence boundary
        if end < len(text):
            # Look for the last sentence-ending punctuation within the chunk
            search_region = text[start:end]
            for delimiter in [". ", ".\n", "? ", "!\n", "! ", "?\n", "\n\n"]:
                last_break = search_region.rfind(delimiter)
                if last_break != -1:
                    end = start + last_break + len(delimiter)
                    break

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(Chunk(
                text=chunk_text,
                chunk_index=chunk_index,
                start_char=start,
                end_char=end,
            ))
            chunk_index += 1

        # Move start forward, accounting for overlap
        start = end - chunk_overlap if end < len(text) else end

    return chunks


def chunk_semantic(
    text: str,
    max_chunk_size: int | None = None,
) -> list[Chunk]:
    """Split text at paragraph boundaries, merging small paragraphs.

    Groups paragraphs together until they exceed max_chunk_size,
    keeping semantically related text together.
    """
    max_chunk_size = max_chunk_size or settings.chunk_size

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    chunks = []
    current_parts: list[str] = []
    current_length = 0
    char_offset = 0
    chunk_index = 0

    for paragraph in paragraphs:
        para_len = len(paragraph)

        # If adding this paragraph would exceed the limit, flush current chunk
        if current_length + para_len > max_chunk_size and current_parts:
            chunk_text = "\n\n".join(current_parts)
            chunks.append(Chunk(
                text=chunk_text,
                chunk_index=chunk_index,
                start_char=char_offset,
                end_char=char_offset + len(chunk_text),
            ))
            char_offset += len(chunk_text) + 2  # account for \n\n separator
            chunk_index += 1
            current_parts = []
            current_length = 0

        current_parts.append(paragraph)
        current_length += para_len

    # Flush remaining content
    if current_parts:
        chunk_text = "\n\n".join(current_parts)
        chunks.append(Chunk(
            text=chunk_text,
            chunk_index=chunk_index,
            start_char=char_offset,
            end_char=char_offset + len(chunk_text),
        ))

    return chunks


# Strategy registry
STRATEGIES = {
    "fixed": chunk_fixed_size,
    "semantic": chunk_semantic,
}


def chunk_text(text: str, strategy: str = "fixed", **kwargs) -> list[Chunk]:
    """Chunk text using the specified strategy."""
    chunker = STRATEGIES.get(strategy)
    if chunker is None:
        raise ValueError(f"Unknown chunking strategy: {strategy}. Available: {list(STRATEGIES.keys())}")
    return chunker(text, **kwargs)
