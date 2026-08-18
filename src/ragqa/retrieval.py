"""Retrieval: turning a question into a ranked, filtered set of cited passages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

from .config import Settings, get_settings
from .store import build_store


@dataclass
class RetrievedChunk:
    """One passage, with everything needed to cite and to judge it."""

    text: str
    score: float          # cosine similarity in [0, 1]; higher is closer
    distance: float       # what Chroma actually returned; lower is closer
    metadata: dict[str, Any]

    @property
    def citation(self) -> str:
        """A human-checkable pointer, as specific as the source format allows."""
        name = self.metadata.get("filename", "unknown")
        if (page := self.metadata.get("page")) is not None:
            return f"{name} (page {page})"
        if (row := self.metadata.get("row")) is not None:
            return f"{name} (row {row})"
        if (index := self.metadata.get("chunk_index")) is not None:
            return f"{name} (chunk {index + 1})"
        return name

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "score": round(self.score, 4),
            "distance": round(self.distance, 4),
            "citation": self.citation,
            "source": self.metadata.get("source"),
            "filename": self.metadata.get("filename"),
            "filetype": self.metadata.get("filetype"),
            "page": self.metadata.get("page"),
            "row": self.metadata.get("row"),
            "chunk_id": self.metadata.get("chunk_id"),
        }


def _metadata_filter(filetype: str | None, filename: str | None) -> dict | None:
    """Build a Chroma `where` clause.

    Filtering in the store rather than in Python after the fact. Post-filtering a top-k
    result set is the common mistake: ask for 5, filter to PDFs, and you may be left with
    one - the filter silently changes how many results you get instead of which ones.
    """
    clauses = []
    if filetype:
        clauses.append({"filetype": {"$eq": filetype.lower().lstrip(".")}})
    if filename:
        clauses.append({"filename": {"$eq": filename}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def retrieve(
    question: str,
    top_k: int | None = None,
    max_distance: float | None = None,
    filetype: str | None = None,
    filename: str | None = None,
    settings: Settings | None = None,
    store=None,
) -> list[RetrievedChunk]:
    """Find the passages most relevant to a question.

    :param top_k: how many to return before thresholding
    :param max_distance: cosine distance ceiling; passages further away are dropped

    Returning fewer than ``top_k`` results, or none at all, is a valid and intended
    outcome. A fixed k with no threshold always returns k passages, including for a
    question the corpus cannot answer - and a generator handed five irrelevant passages
    will use them, which is precisely how a RAG system produces a confident answer built
    from nothing.
    """
    settings = settings or get_settings()
    store = store if store is not None else build_store(settings)

    k = top_k if top_k is not None else settings.top_k
    ceiling = max_distance if max_distance is not None else settings.max_distance

    if not question or not question.strip():
        return []

    results: list[tuple[Document, float]] = store.similarity_search_with_score(
        question,
        k=k,
        filter=_metadata_filter(filetype, filename),
    )

    chunks: list[RetrievedChunk] = []
    for document, distance in results:
        if distance > ceiling:
            continue
        chunks.append(
            RetrievedChunk(
                text=document.page_content,
                # Reported as similarity as well as distance, because "0.82 similar" is
                # readable and "0.18 distant" invites the reader to get it backwards.
                score=max(0.0, 1.0 - float(distance)),
                distance=float(distance),
                metadata=dict(document.metadata),
            )
        )
    return chunks
