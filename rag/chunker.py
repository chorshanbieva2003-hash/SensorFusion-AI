"""Split loaded documents into retrievable chunks with stable IDs."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings
from rag.document_loader import LoadedDocument

_TITLE_RE = re.compile(r"^#[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_SECTION_RE = re.compile(r"^##[ \t]+(.+?)[ \t]*$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    """One retrievable piece of a document.

    Attributes:
        chunk_id: Stable reference, e.g. "sensor_fusion.md::002".
        source: Source file name.
        file_type: File type ("md", "txt", "pdf").
        title: Document title (first "# " heading), or "" if none.
        section: Section heading ("## "), or "" if the document has none.
        chunk_index: Position of the chunk within its document (from 0).
        text: Chunk text, starting with a "Title > Section" header line.
    """

    chunk_id: str
    source: str
    file_type: str
    title: str
    section: str
    chunk_index: int
    text: str

    @property
    def metadata(self) -> dict[str, str | int]:
        """Metadata for the vector store (strings and integers only)."""
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "file_type": self.file_type,
            "title": self.title,
            "section": self.section,
            "chunk_index": self.chunk_index,
        }


def _split_sections(doc: LoadedDocument) -> tuple[str, list[tuple[str, str]]]:
    """Split a document into (section_heading, body) pairs.

    Returns the document title and the sections. Only Markdown files are
    split on headings; other file types come back as a single section.
    """
    text = doc.text
    if doc.file_type != "md":
        return "", [("", text.strip())]

    title_match = _TITLE_RE.search(text)
    title = title_match.group(1) if title_match else ""
    matches = list(_SECTION_RE.finditer(text))

    if not matches:
        body = _TITLE_RE.sub("", text, count=1) if title_match else text
        return title, [("", body.strip())]

    sections: list[tuple[str, str]] = []
    preamble = text[: matches[0].start()]
    if title_match:
        preamble = _TITLE_RE.sub("", preamble, count=1)
    if preamble.strip():
        sections.append(("Introduction", preamble.strip()))

    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        if body:
            sections.append((match.group(1), body))
    return title, sections


def chunk_document(
    doc: LoadedDocument,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """Split one document into chunks.

    Args:
        doc: The loaded document.
        chunk_size: Maximum characters of body text per chunk
            (default: settings.chunk_size).
        chunk_overlap: Characters shared between consecutive pieces of a long
            section (default: settings.chunk_overlap).

    Raises:
        ValueError: If the size or overlap values are invalid.
    """
    size = settings.chunk_size if chunk_size is None else chunk_size
    overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    if size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {size}")
    if not 0 <= overlap < size:
        raise ValueError(f"chunk_overlap must be in [0, chunk_size), got {overlap}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    title, sections = _split_sections(doc)

    chunks: list[Chunk] = []
    for section, body in sections:
        pieces = [body] if len(body) <= size else splitter.split_text(body)
        header = " > ".join(part for part in (title, section) if part)
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.source}::{index:03d}",
                    source=doc.source,
                    file_type=doc.file_type,
                    title=title,
                    section=section,
                    chunk_index=index,
                    text=f"{header}\n\n{piece}" if header else piece,
                )
            )
    return chunks


def chunk_documents(
    documents: Sequence[LoadedDocument],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """Chunk several documents, preserving their order."""
    return [
        chunk
        for doc in documents
        for chunk in chunk_document(doc, chunk_size, chunk_overlap)
    ]