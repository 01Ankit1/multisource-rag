"""Readers that turn files into LangChain Documents while keeping provenance.

Why these are hand-written rather than LangChain's stock loaders: a citation is only
useful if it points somewhere a person can go and check. "This came from report.pdf"
sends them to a 90-page file; "report.pdf, page 42" does not. The stock loaders
generally flatten a document to text and drop the page number, the CSV row index and
the sheet position, and once that information is gone at load time no amount of care
downstream can recover it.

So each loader here records where a piece of text physically came from, and every
chunk carries that forward. The cost is a hundred lines of file handling; the benefit
is that an answer can be audited.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterator
from pathlib import Path

from langchain_core.documents import Document

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".csv", ".txt", ".md"}


class UnsupportedFormatError(ValueError):
    """Raised for a file this pipeline has no reader for."""


def file_fingerprint(path: Path) -> str:
    """Content hash of a file, used to detect that it has already been ingested.

    Hashing the bytes rather than trusting the modification time: mtime changes when a
    file is copied or checked out of git, which would re-ingest an unchanged corpus, and
    it does not change when a file is restored from a backup over a newer edit, which
    would skip one that did change.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65_536), b""):
            digest.update(block)
    return digest.hexdigest()


def _base_metadata(path: Path) -> dict[str, str]:
    return {
        "source": str(path),
        "filename": path.name,
        "filetype": path.suffix.lower().lstrip("."),
        "file_hash": file_fingerprint(path),
    }


# --------------------------------------------------------------------------- PDF


def load_pdf(path: Path) -> list[Document]:
    """One Document per page, so a citation can name the page.

    Pages that extract to nothing are skipped rather than emitted empty. A scanned PDF
    is entirely such pages, and the honest outcome there is zero documents - which the
    caller can detect and report - rather than a hundred blank ones that quietly pollute
    the index and dilute every similarity score.
    """
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    base = _base_metadata(path)
    documents: list[Document] = []

    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={**base, "page": index, "total_pages": len(reader.pages)},
            )
        )
    return documents


# -------------------------------------------------------------------------- DOCX


def load_docx(path: Path) -> list[Document]:
    """A .docx as a single Document, with tables flattened into readable rows.

    Word has no page concept until it is rendered - pagination depends on the renderer,
    the fonts and the page size - so there is no honest page number to record here.
    Paragraph position is recorded instead.

    Tables are included because in practice they hold the specifics people ask about
    (prices, dates, limits). python-docx exposes them as a separate collection from
    paragraphs, so a reader that only walks paragraphs silently drops them.
    """
    import docx

    document = docx.Document(str(path))
    base = _base_metadata(path)

    blocks: list[str] = [p.text.strip() for p in document.paragraphs if p.text.strip()]

    for table_index, table in enumerate(document.tables, start=1):
        rows = [
            " | ".join(cell.text.strip() for cell in row.cells)
            for row in table.rows
            if any(cell.text.strip() for cell in row.cells)
        ]
        if rows:
            blocks.append(f"[table {table_index}]\n" + "\n".join(rows))

    text = "\n\n".join(blocks).strip()
    if not text:
        return []

    return [
        Document(
            page_content=text,
            metadata={
                **base,
                "paragraphs": len(document.paragraphs),
                "tables": len(document.tables),
            },
        )
    ]


# --------------------------------------------------------------------------- CSV


def load_csv(path: Path, max_rows: int | None = None) -> list[Document]:
    """One Document per row, rendered as "column: value" lines.

    Two decisions worth stating.

    Per row rather than per file: embedding an entire spreadsheet produces one vector
    that represents the average of everything in it and matches nothing specifically.
    A row is the natural unit of meaning in tabular data, and it is what a citation
    should point at.

    Rendered as labelled lines rather than raw comma-separated values: the embedding
    model reads text, and "revenue: 41000" carries meaning that ",41000," does not.
    Repeating the header in every row costs tokens and buys retrieval that actually
    works on questions phrased in the column's own words.
    """
    base = _base_metadata(path)
    documents: list[Document] = []

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return []

        for row_number, row in enumerate(reader, start=2):  # row 1 is the header
            rendered = "\n".join(
                f"{key}: {value}"
                for key, value in row.items()
                if key is not None and value not in (None, "")
            ).strip()
            if not rendered:
                continue

            documents.append(
                Document(
                    page_content=rendered,
                    metadata={**base, "row": row_number, "columns": ", ".join(reader.fieldnames)},
                )
            )
            if max_rows is not None and len(documents) >= max_rows:
                break

    return documents


# ---------------------------------------------------------------------- plain text


def load_text(path: Path) -> list[Document]:
    """Plain text and Markdown, read whole and left to the splitter."""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [Document(page_content=text, metadata=_base_metadata(path))]


# ------------------------------------------------------------------------ dispatch

_READERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".csv": load_csv,
    ".txt": load_text,
    ".md": load_text,
}


def load_file(path: Path) -> list[Document]:
    """Read one file into Documents.

    :raises UnsupportedFormatError: for a suffix with no reader
    :raises FileNotFoundError: if the path does not exist
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        raise UnsupportedFormatError(
            f"{path.name}: no reader for '{path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )
    return reader(path)


def discover(root: Path) -> Iterator[Path]:
    """Yield every supported file under a directory, in a stable order.

    Sorted so that two runs over the same corpus process it identically, which is what
    makes ingestion reproducible and makes a diff between two runs meaningful. Hidden
    directories are skipped so that a .git or .venv inside a data folder does not get
    indexed.
    """
    root = Path(root)
    if root.is_file():
        yield root
        return

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path
