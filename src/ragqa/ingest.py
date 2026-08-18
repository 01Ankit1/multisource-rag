"""The ingestion pipeline: discover, read, split, embed, upsert.

The property this module is built around is that running it twice is the same as running
it once. That matters more than it sounds: ingestion is the operation people re-run - after
adding a file, after a crash, from a cron job - and a pipeline that duplicates on re-run
degrades retrieval quality every time it is used, because duplicate chunks crowd genuinely
different sources out of the top k.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from .chunking import split_documents
from .config import Settings, get_settings
from .loaders import UnsupportedFormatError, discover, load_file
from .store import build_store, existing_ids

logger = logging.getLogger(__name__)


@dataclass
class IngestReport:
    """What an ingestion run did, in enough detail to explain itself."""

    files_seen: int = 0
    files_read: int = 0
    files_failed: int = 0
    chunks_created: int = 0
    chunks_written: int = 0
    chunks_skipped: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return self.files_failed == 0

    def as_dict(self) -> dict:
        return {
            "files_seen": self.files_seen,
            "files_read": self.files_read,
            "files_failed": self.files_failed,
            "chunks_created": self.chunks_created,
            "chunks_written": self.chunks_written,
            "chunks_skipped": self.chunks_skipped,
            "failures": [{"file": name, "error": message} for name, message in self.failures],
        }


def ingest_documents(
    documents: list[Document],
    settings: Settings | None = None,
    store=None,
    batch_size: int = 256,
) -> IngestReport:
    """Split, embed and upsert already-loaded documents."""
    settings = settings or get_settings()
    store = store if store is not None else build_store(settings)
    report = IngestReport()

    chunks = split_documents(documents, settings)
    report.chunks_created = len(chunks)
    if not chunks:
        return report

    # Written in batches rather than all at once. Embedding is the expensive step and
    # holding every vector for a large corpus in memory before the first write is how
    # ingestion runs get killed by the OOM killer three quarters of the way through.
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        ids = [chunk.metadata["chunk_id"] for chunk in batch]

        already = existing_ids(store, ids)
        fresh = [
            (chunk, identifier)
            for chunk, identifier in zip(batch, ids, strict=True)
            if identifier not in already
        ]
        report.chunks_skipped += len(batch) - len(fresh)

        if not fresh:
            continue

        store.add_documents(
            documents=[chunk for chunk, _ in fresh],
            ids=[identifier for _, identifier in fresh],
        )
        report.chunks_written += len(fresh)

    return report


def ingest_path(
    root: Path | str | None = None,
    settings: Settings | None = None,
    store=None,
) -> IngestReport:
    """Ingest every supported file under a path.

    One unreadable file does not stop the run. A corpus is usually a shared folder
    containing at least one password-protected PDF or zero-byte placeholder, and aborting
    on the first of them means nothing gets indexed at all. Failures are collected and
    reported instead, so the outcome is "97 of 98 files, here is the one that failed".
    """
    settings = settings or get_settings()
    root = Path(root) if root is not None else settings.data_dir
    store = store if store is not None else build_store(settings)

    report = IngestReport()
    documents: list[Document] = []

    for path in discover(root):
        report.files_seen += 1
        try:
            loaded = load_file(path)
        except (UnsupportedFormatError, FileNotFoundError, OSError, ValueError) as exc:
            report.files_failed += 1
            report.failures.append((str(path), f"{type(exc).__name__}: {exc}"))
            logger.warning("skipping %s: %s", path, exc)
            continue
        except Exception as exc:  # a malformed file can raise almost anything
            report.files_failed += 1
            report.failures.append((str(path), f"{type(exc).__name__}: {exc}"))
            logger.warning("skipping %s: %s", path, exc)
            continue

        if not loaded:
            # Read cleanly but produced no text - a scanned PDF, or an empty file. Not a
            # failure, but worth surfacing, because silently indexing nothing from a
            # document the user expected to be searchable is the most confusing outcome
            # this pipeline can produce.
            report.failures.append((str(path), "no extractable text (scanned or empty?)"))
            continue

        report.files_read += 1
        documents.extend(loaded)

    if documents:
        write_report = ingest_documents(documents, settings, store)
        report.chunks_created = write_report.chunks_created
        report.chunks_written = write_report.chunks_written
        report.chunks_skipped = write_report.chunks_skipped

    return report
