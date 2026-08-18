"""Splitting documents into retrievable chunks.

A chunk is the unit that gets embedded, retrieved and cited, which makes chunk size the
single most consequential parameter in a RAG system. Too large and every chunk matches
everything weakly, because one vector is being asked to represent several ideas. Too
small and the retrieved text has no context - a sentence that answers the question but
does not say what it is about.
"""

from __future__ import annotations

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings, get_settings


def build_splitter(settings: Settings | None = None) -> RecursiveCharacterTextSplitter:
    """A splitter that prefers to break at structural boundaries.

    The separator list is ordered from strongest boundary to weakest: paragraph, line,
    sentence, clause, word, character. The splitter only falls to a weaker separator when
    a piece is still too large, so a document with paragraphs is cut between paragraphs
    and a wall of unbroken text still gets cut somewhere rather than being emitted whole.

    That ordering is why this is worth configuring rather than splitting every N
    characters: a fixed-width cut lands mid-sentence most of the time, and half a
    sentence embeds to a vector that means something other than either half.
    """
    settings = settings or get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        length_function=len,
        keep_separator=True,
    )


def chunk_id(text: str, metadata: dict) -> str:
    """A deterministic id for a chunk, derived from its content and its origin.

    This is what makes ingestion idempotent. Re-running over an unchanged corpus
    produces the same ids, so the upsert overwrites rather than duplicating. Without it
    every ingestion run multiplies the index, and duplicate chunks then crowd out
    genuinely different results from a top-k query - a corpus ingested three times
    returns three copies of the same passage instead of three distinct sources.

    Content and location are both included: the same sentence appearing in two different
    files is two legitimately different citations and must not collapse into one entry.
    """
    locator = "|".join(
        str(metadata.get(key, ""))
        for key in ("source", "page", "row", "chunk_index")
    )
    return hashlib.sha256(f"{locator}|{text}".encode()).hexdigest()[:32]


def split_documents(
    documents: list[Document], settings: Settings | None = None
) -> list[Document]:
    """Split documents into chunks, preserving and extending their metadata.

    Each chunk keeps everything its parent carried - filename, page, row - and gains its
    position within the parent, so a citation can say "page 42, chunk 2 of 5" and a
    reader can reassemble the original order.
    """
    settings = settings or get_settings()
    splitter = build_splitter(settings)
    chunks: list[Document] = []

    for document in documents:
        pieces = splitter.split_text(document.page_content)
        total = len(pieces)

        for index, piece in enumerate(pieces):
            text = piece.strip()
            if not text:
                continue
            metadata = {
                **document.metadata,
                "chunk_index": index,
                "chunk_total": total,
            }
            metadata["chunk_id"] = chunk_id(text, metadata)
            chunks.append(Document(page_content=text, metadata=metadata))

    return chunks
