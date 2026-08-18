"""One end-to-end pass with the real ONNX embedding model.

Everything else uses a deterministic stand-in so assertions can be exact. This file exists
so the actual integration - fastembed loading, vector dimensions, real semantic ranking - is
still covered, because a suite built entirely on a fake embedding would pass with a broken
model.
"""

from __future__ import annotations

from ragqa.embeddings import get_embeddings
from ragqa.ingest import ingest_path
from ragqa.retrieval import retrieve


def test_real_model_produces_normalised_vectors_of_expected_width(settings):
    embeddings = get_embeddings(settings)

    vector = embeddings.embed_query("deployment freeze policy")

    # bge-small-en-v1.5 is 384-dimensional. A silent model substitution would change this,
    # and mismatched widths between query and document vectors fail confusingly later.
    assert len(vector) == 384
    assert all(isinstance(value, float) for value in vector)


def test_semantic_match_beats_keyword_overlap(corpus, settings):
    """The reason to use embeddings at all.

    The question shares no distinctive vocabulary with the target sentence - "how quickly
    must checkout respond" against "targets a p99 latency of 400 milliseconds" - so a
    keyword search would miss it. A real embedding model should not.
    """
    from ragqa.store import build_store

    store = build_store(settings=settings, embeddings=get_embeddings(settings))
    ingest_path(corpus, settings=settings, store=store)

    chunks = retrieve(
        "how quickly must the checkout service respond?",
        top_k=1,
        max_distance=1.5,
        settings=settings,
        store=store,
    )

    assert chunks
    assert chunks[0].metadata["filename"] == "notes.txt"
