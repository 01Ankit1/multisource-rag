"""The Chroma vector store, in either embedded or client/server mode.

Both modes exist for a real reason rather than for flexibility's sake. Embedded is right
for development and tests: no process to start, no port to wait on, and a temporary
directory per test gives perfect isolation. Client/server is right for Compose and
deployment: the API becomes stateless, so several replicas share one index instead of
each building its own copy.

The distinction is a single configuration value, and nothing above this module knows
which one is in use.
"""

from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from .config import Settings, get_settings
from .embeddings import get_embeddings


def build_store(
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
) -> Chroma:
    """Open (or create) the vector store."""
    settings = settings or get_settings()
    embeddings = embeddings or get_embeddings(settings)

    # Cosine, stated explicitly. Chroma's default is squared L2, and for normalised
    # embeddings the two rank identically - but only cosine distance has a stable,
    # interpretable range, which is what makes a fixed similarity threshold meaningful
    # across corpora instead of something that has to be retuned for every dataset.
    collection_metadata = {"hnsw:space": "cosine"}

    if settings.chroma_host:
        import chromadb

        client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
        return Chroma(
            client=client,
            collection_name=settings.collection,
            embedding_function=embeddings,
            collection_metadata=collection_metadata,
        )

    settings.persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection,
        embedding_function=embeddings,
        persist_directory=str(settings.persist_dir),
        collection_metadata=collection_metadata,
    )


def collection_size(store: Chroma) -> int:
    """Number of chunks currently indexed."""
    try:
        return store._collection.count()
    except Exception:
        return 0


def existing_ids(store: Chroma, candidate_ids: list[str]) -> set[str]:
    """Which of these chunk ids are already in the index.

    Asked before writing so that an unchanged corpus costs nothing to re-ingest. The
    lookup is by id and is bounded by the batch size, so this stays cheap even against a
    large collection - the alternative, fetching every id in the collection to compare
    locally, gets slower as the index grows and is the usual reason "incremental"
    ingestion turns out not to be.
    """
    if not candidate_ids:
        return set()
    try:
        found = store._collection.get(ids=candidate_ids, include=[])
        return set(found.get("ids", []))
    except Exception:
        # A missing collection is not an error here - it means nothing is indexed yet.
        return set()
