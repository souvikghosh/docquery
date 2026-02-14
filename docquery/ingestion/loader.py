"""Document loaders for PDF, text, and markdown files."""

from dataclasses import dataclass
from pathlib import Path

from PyPDF2 import PdfReader


@dataclass
class LoadedDocument:
    """A document loaded from a file source."""
    content: str
    filename: str
    file_type: str
    num_pages: int | None = None


def load_pdf(file_path: str | Path) -> LoadedDocument:
    """Load text content from a PDF file."""
    path = Path(file_path)
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    content = "\n\n".join(pages)
    return LoadedDocument(
        content=content,
        filename=path.name,
        file_type="pdf",
        num_pages=len(reader.pages),
    )


def load_text(file_path: str | Path) -> LoadedDocument:
    """Load content from a plain text file."""
    path = Path(file_path)
    content = path.read_text(encoding="utf-8")
    return LoadedDocument(
        content=content,
        filename=path.name,
        file_type="text",
    )


def load_markdown(file_path: str | Path) -> LoadedDocument:
    """Load content from a markdown file."""
    path = Path(file_path)
    content = path.read_text(encoding="utf-8")
    return LoadedDocument(
        content=content,
        filename=path.name,
        file_type="markdown",
    )


def load_from_string(content: str, filename: str) -> LoadedDocument:
    """Create a LoadedDocument from raw string content."""
    suffix = Path(filename).suffix.lower()
    file_type = {".pdf": "pdf", ".md": "markdown"}.get(suffix, "text")
    return LoadedDocument(content=content, filename=filename, file_type=file_type)


# Map file extensions to their loaders
LOADERS = {
    ".pdf": load_pdf,
    ".txt": load_text,
    ".md": load_markdown,
    ".markdown": load_markdown,
}


def load_document(file_path: str | Path) -> LoadedDocument:
    """Auto-detect file type and load document."""
    path = Path(file_path)
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type: {path.suffix}. Supported: {list(LOADERS.keys())}")
    return loader(path)
