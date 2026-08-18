"""FastAPI query API.

The store and the embedding model are built once at startup, not per request. Loading a
130MB ONNX model on every query would make request latency a model-load benchmark, and
opening a second handle to the same embedded Chroma directory concurrently is a good way
to corrupt it.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, status
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .ingest import ingest_path
from .qa import answer_question
from .retrieval import retrieve
from .store import build_store, collection_size

logger = logging.getLogger(__name__)

_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("opening vector store (collection=%s)", settings.collection)
    _state["settings"] = settings
    _state["store"] = build_store(settings)
    # Embed one throwaway string so the model is resident before the first real request.
    # Without it the first user to ask a question pays the model load, and a cold p99 that
    # is 30x the warm one looks like a performance bug rather than a startup cost.
    _state["store"].embeddings.embed_query("warmup")
    logger.info("ready: %d chunks indexed", collection_size(_state["store"]))
    yield
    _state.clear()


app = FastAPI(
    title="Multi-Source RAG Q&A",
    description=(
        "Question answering over PDF, DOCX, CSV, TXT and Markdown, with citations. "
        "Every answer names the file and the page or row it came from."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def store_dep():
    store = _state.get("store")
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vector store is not ready",
        )
    return store


def settings_dep() -> Settings:
    return _state.get("settings") or get_settings()


# --------------------------------------------------------------------------- schemas


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    max_distance: float | None = Field(
        default=None, ge=0.0, le=2.0,
        description="Cosine distance ceiling. Lower is stricter. Passages beyond it are dropped.",
    )
    filetype: str | None = Field(default=None, description="Restrict to one format, e.g. 'pdf'.")
    filename: str | None = Field(default=None, description="Restrict to one file.")
    include_answer: bool = Field(
        default=True,
        description="False returns passages only, skipping answer generation.",
    )


class IngestRequest(BaseModel):
    path: str | None = Field(default=None, description="Defaults to the configured data directory.")


# ---------------------------------------------------------------------------- routes


@app.get("/health", tags=["ops"])
def health(store=Depends(store_dep)) -> dict[str, Any]:
    """Liveness plus the one fact that actually matters: is anything indexed."""
    count = collection_size(store)
    return {
        "status": "ok",
        "chunks_indexed": count,
        # An empty index is not a failure but it is the reason almost every "the API
        # returns nothing" report happens, so it is called out rather than left to be
        # inferred from a zero.
        "warning": None if count else "index is empty - run ingestion first",
    }


@app.get("/stats", tags=["ops"])
def stats(store=Depends(store_dep), settings: Settings = Depends(settings_dep)) -> dict[str, Any]:
    """Index size and the retrieval parameters currently in force."""
    return {
        "collection": settings.collection,
        "chunks_indexed": collection_size(store),
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "default_top_k": settings.top_k,
        "default_max_distance": settings.max_distance,
        "generation_enabled": settings.generation_enabled,
        "mode": "server" if settings.chroma_host else "embedded",
    }


@app.post("/query", tags=["query"])
def query(
    request: QueryRequest,
    store=Depends(store_dep),
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    """Answer a question, or return the passages that would answer it.

    ``took_ms`` is measured server-side and returned with every response, so a caller can
    see retrieval latency without needing access to the metrics endpoint.
    """
    started = time.perf_counter()

    if request.include_answer:
        result = answer_question(
            request.question,
            top_k=request.top_k,
            max_distance=request.max_distance,
            filetype=request.filetype,
            filename=request.filename,
            settings=settings,
            store=store,
        ).as_dict()
    else:
        chunks = retrieve(
            request.question,
            top_k=request.top_k,
            max_distance=request.max_distance,
            filetype=request.filetype,
            filename=request.filename,
            settings=settings,
            store=store,
        )
        result = {
            "question": request.question,
            "answer": None,
            "generated": False,
            "sources": [chunk.as_dict() for chunk in chunks],
            "source_count": len(chunks),
        }

    result["took_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return result


@app.get("/search", tags=["query"])
def search(
    q: str = Query(min_length=1, max_length=2000),
    top_k: int = Query(default=5, ge=1, le=50),
    max_distance: float | None = Query(default=None, ge=0.0, le=2.0),
    filetype: str | None = Query(default=None),
    store=Depends(store_dep),
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    """Retrieval only, as a GET so it can be driven from a browser or curl."""
    started = time.perf_counter()
    chunks = retrieve(
        q,
        top_k=top_k,
        max_distance=max_distance,
        filetype=filetype,
        settings=settings,
        store=store,
    )
    return {
        "query": q,
        "results": [chunk.as_dict() for chunk in chunks],
        "result_count": len(chunks),
        "took_ms": round((time.perf_counter() - started) * 1000, 2),
    }


@app.post("/ingest", status_code=status.HTTP_202_ACCEPTED, tags=["ingest"])
def ingest(
    request: IngestRequest,
    store=Depends(store_dep),
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    """Ingest a file or directory.

    Synchronous, and returns 202 with a full report rather than a job id. For a corpus of
    this size the run finishes in seconds, and a caller that gets counts back immediately
    can tell the difference between "indexed 900 chunks" and "read 0 files" - which a
    fire-and-forget job id hides until someone goes looking in the logs.
    """
    target = Path(request.path) if request.path else settings.data_dir
    if not target.exists():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"path does not exist: {target}",
        )

    report = ingest_path(target, settings=settings, store=store)
    return {
        "path": str(target),
        **report.as_dict(),
        "chunks_indexed_total": collection_size(store),
    }
