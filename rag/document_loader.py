"""Load technical documents (Markdown, TXT, PDF) for the RAG pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".pdf"})


class DocumentLoadError(Exception):
    """Raised when a document cannot be read or contains no text."""


@dataclass(frozen=True)
class LoadedDocument:
    """The extracted text of one source file.

    Attributes:
        source: File name, used for citations (e.g. "sensor_fusion.md").
        path: Full path of the file on disk.
        file_type: Lower-case extension without the dot ("md", "txt", "pdf").
        text: Extracted text content.
    """

    source: str
    path: Path
    file_type: str
    text: str


def _read_text_file(path: Path) -> str:
    """Read a Markdown or TXT file as UTF-8 (a BOM is tolerated)."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentLoadError(f"{path.name} is not valid UTF-8 text: {exc}") from exc


def _read_pdf(path: Path) -> str:
    """Extract text from a PDF, marking each page with a [Page N] prefix."""
    try:
        reader = PdfReader(str(path))
        pages: list[str] = []
        for number, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append(f"[Page {number}]\n{page_text}")
            else:
                logger.warning("%s: page %d has no extractable text", path.name, number)
    except Exception as exc:  # pypdf raises several different error types
        raise DocumentLoadError(f"Could not read PDF {path.name}: {exc}") from exc
    return "\n\n".join(pages)


def load_document(path: str | Path) -> LoadedDocument:
    """Load one document and return its text with source metadata.

    Raises:
        FileNotFoundError: If the file does not exist.
        DocumentLoadError: If the type is unsupported, the file cannot be
            read, or it contains no text.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Document not found: {file_path}")

    extension = file_path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported file type {extension!r} for {file_path.name}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    text = _read_pdf(file_path) if extension == ".pdf" else _read_text_file(file_path)
    if not text.strip():
        raise DocumentLoadError(f"{file_path.name} contains no extractable text")

    return LoadedDocument(
        source=file_path.name,
        path=file_path.resolve(),
        file_type=extension.lstrip("."),
        text=text,
    )


def load_directory(directory: str | Path) -> list[LoadedDocument]:
    """Load every supported document in a directory (non-recursive).

    Files are processed in sorted order. A file that fails to load is logged
    and skipped; other files are still loaded.

    Raises:
        FileNotFoundError: If the directory does not exist.
    """
    folder = Path(directory)
    if not folder.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {folder}")

    documents: list[LoadedDocument] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            documents.append(load_document(path))
        except DocumentLoadError as exc:
            logger.warning("Skipping %s: %s", path.name, exc)
    return documents