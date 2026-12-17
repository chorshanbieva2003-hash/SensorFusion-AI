"""Tests for the document loader and chunker (no embedding model needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import settings
from rag.chunker import chunk_document, chunk_documents
from rag.document_loader import (
    DocumentLoadError,
    LoadedDocument,
    load_directory,
    load_document,
)


def _make_pdf(pages: list[str]) -> bytes:
    """Build a minimal text PDF. Page texts must not contain parentheses."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {5 + 2 * i} 0 R /Resources << /Font << /F1 3 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref_start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_start}\n%%EOF\n"
    ).encode()
    return bytes(out)


def _doc(text: str, file_type: str = "md", source: str = "doc.md") -> LoadedDocument:
    return LoadedDocument(source=source, path=Path(source), file_type=file_type, text=text)


# ------------------------------------------------------------------ loader
def test_load_markdown_and_txt(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# Title\n\nHello", encoding="utf-8")
    (tmp_path / "b.txt").write_text("plain text", encoding="utf-8")
    md = load_document(tmp_path / "a.md")
    txt = load_document(tmp_path / "b.txt")
    assert (md.source, md.file_type) == ("a.md", "md")
    assert (txt.source, txt.file_type, txt.text) == ("b.txt", "txt", "plain text")


def test_utf8_bom_is_stripped(tmp_path: Path) -> None:
    (tmp_path / "bom.md").write_bytes(b"\xef\xbb\xbf# Title\n\nbody")
    assert load_document(tmp_path / "bom.md").text.startswith("# Title")


def test_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_document("does_not_exist.md")


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    (tmp_path / "x.ini").write_text("[a]", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="Unsupported"):
        load_document(tmp_path / "x.ini")


def test_empty_file_raises(tmp_path: Path) -> None:
    (tmp_path / "empty.md").write_text("   \n", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="no extractable text"):
        load_document(tmp_path / "empty.md")


def test_invalid_utf8_raises(tmp_path: Path) -> None:
    (tmp_path / "bad.txt").write_bytes(b"\xff\xff\xff")
    with pytest.raises(DocumentLoadError, match="UTF-8"):
        load_document(tmp_path / "bad.txt")


def test_pdf_text_and_page_markers(tmp_path: Path) -> None:
    (tmp_path / "t.pdf").write_bytes(_make_pdf(["Camera occlusion page one", "Radar multipath page two"]))
    doc = load_document(tmp_path / "t.pdf")
    assert doc.file_type == "pdf"
    assert "[Page 1]" in doc.text and "[Page 2]" in doc.text
    assert "occlusion" in doc.text and "multipath" in doc.text


def test_pdf_without_text_raises(tmp_path: Path) -> None:
    (tmp_path / "blank.pdf").write_bytes(_make_pdf([""]))
    with pytest.raises(DocumentLoadError, match="no extractable text"):
        load_document(tmp_path / "blank.pdf")


def test_corrupt_pdf_raises(tmp_path: Path) -> None:
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    with pytest.raises(DocumentLoadError):
        load_document(tmp_path / "broken.pdf")


def test_load_directory_sorted_and_tolerant(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("# B\n\nbody", encoding="utf-8")
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "notes.docx").write_text("ignored", encoding="utf-8")
    (tmp_path / "empty.md").write_text("", encoding="utf-8")  # fails, must be skipped
    assert [d.source for d in load_directory(tmp_path)] == ["a.txt", "b.md"]


def test_load_directory_missing_folder_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_directory("no_such_folder")


def test_real_knowledge_base_loads() -> None:
    sources = [d.source for d in load_directory(settings.knowledge_base_dir)]
    assert sources == [
        "sensor_characteristics.md",
        "sensor_failure_modes.md",
        "sensor_fusion.md",
    ]


# ----------------------------------------------------------------- chunker
def test_real_knowledge_base_chunks() -> None:
    chunks = chunk_documents(load_directory(settings.knowledge_base_dir))
    assert len(chunks) == 17
    assert len({c.chunk_id for c in chunks}) == 17
    for chunk in chunks:
        assert chunk.text.startswith(chunk.title)
        assert chunk.section in chunk.text.splitlines()[0]
        assert chunk.chunk_id.startswith(chunk.source + "::")


def test_chunk_ids_are_stable() -> None:
    docs = load_directory(settings.knowledge_base_dir)
    assert chunk_documents(docs) == chunk_documents(docs)


def test_long_section_is_split_with_same_header() -> None:
    body = " ".join(f"word{i}" for i in range(200))
    doc = _doc(f"# Title\n\n## Long\n\n{body}")
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=30)
    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.section == "Long"
        assert chunk.text.startswith("Title > Long")
        assert len(chunk.text) <= 200 + len("Title > Long\n\n")


def test_preamble_becomes_introduction_section() -> None:
    chunks = chunk_document(_doc("# T\n\nintro text\n\n## A\n\nbody of a"))
    assert [c.section for c in chunks] == ["Introduction", "A"]


def test_non_markdown_is_not_split_on_headings() -> None:
    chunks = chunk_document(_doc("## not a heading\n\ntext", file_type="txt", source="x.txt"))
    assert len(chunks) == 1
    assert chunks[0].section == ""
    assert chunks[0].text == "## not a heading\n\ntext"


def test_metadata_has_only_strings_and_ints() -> None:
    chunk = chunk_document(_doc("plain body", file_type="txt", source="x.txt"))[0]
    assert all(isinstance(v, (str, int)) for v in chunk.metadata.values())


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-5, 0), (100, 100), (100, 150), (100, -1)])
def test_invalid_chunk_settings_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_document(_doc("# T\n\n## A\n\nbody"), chunk_size=size, chunk_overlap=overlap)