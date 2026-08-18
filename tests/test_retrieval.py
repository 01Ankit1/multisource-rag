"""Retrieval: thresholds, filters, and returning nothing when nothing fits."""

from __future__ import annotations

import pytest

from ragqa.ingest import ingest_path
from ragqa.qa import answer_question
from ragqa.retrieval import retrieve


@pytest.fixture
def indexed(corpus, settings, store):
    ingest_path(corpus, settings=settings, store=store)
    return store


def test_retrieval_returns_cited_passages(indexed, settings):
    chunks = retrieve("deployment policy review", settings=settings, store=indexed)

    assert chunks
    assert all(chunk.citation for chunk in chunks)
    assert all(chunk.metadata["filename"] for chunk in chunks)


def test_top_k_bounds_the_result_count(indexed, settings):
    assert len(retrieve("revenue", top_k=2, settings=settings, store=indexed)) <= 2


def test_results_are_ordered_by_closeness(indexed, settings):
    chunks = retrieve("quarterly revenue north", top_k=5, settings=settings, store=indexed)

    distances = [chunk.distance for chunk in chunks]
    assert distances == sorted(distances)


def test_score_and_distance_are_inverses(indexed, settings):
    chunks = retrieve("deployment", top_k=3, settings=settings, store=indexed)

    for chunk in chunks:
        assert chunk.score == pytest.approx(max(0.0, 1.0 - chunk.distance))


def test_a_strict_threshold_can_return_nothing(indexed, settings):
    # Returning zero results is a valid outcome, and the reason the threshold exists: a
    # fixed k with no ceiling always returns k passages, including for questions the corpus
    # cannot answer - and a generator handed irrelevant context will use it.
    chunks = retrieve(
        "unrelated question about marine biology",
        max_distance=0.01,
        settings=settings,
        store=indexed,
    )

    assert chunks == []


def test_a_permissive_threshold_returns_more_than_a_strict_one(indexed, settings):
    strict = retrieve("revenue", max_distance=0.3, top_k=10, settings=settings, store=indexed)
    loose = retrieve("revenue", max_distance=2.0, top_k=10, settings=settings, store=indexed)

    assert len(loose) >= len(strict)


def test_filetype_filter_restricts_the_source(indexed, settings):
    chunks = retrieve("revenue", filetype="csv", top_k=10, settings=settings, store=indexed)

    assert chunks
    assert all(chunk.metadata["filetype"] == "csv" for chunk in chunks)


def test_filename_filter_restricts_to_one_file(indexed, settings):
    chunks = retrieve(
        "latency", filename="notes.txt", top_k=10, settings=settings, store=indexed
    )

    assert chunks
    assert all(chunk.metadata["filename"] == "notes.txt" for chunk in chunks)


def test_filter_is_applied_in_the_store_not_after_retrieval(indexed, settings):
    # Filtering after a top-k query silently changes how many results you get rather than
    # which ones. Asking for 3 CSV chunks must give 3 CSV chunks, not "whatever survived".
    chunks = retrieve("north", filetype="csv", top_k=3, settings=settings, store=indexed)

    assert len(chunks) == 3


def test_empty_query_returns_nothing(indexed, settings):
    assert retrieve("   ", settings=settings, store=indexed) == []


def test_csv_citation_names_the_row(indexed, settings):
    chunks = retrieve("north revenue", filetype="csv", top_k=1, settings=settings, store=indexed)

    assert "row" in chunks[0].citation


def test_answer_without_a_key_is_extractive_and_cited(indexed, settings):
    result = answer_question("deployment policy", settings=settings, store=indexed)

    assert result.generated is False
    assert result.sources
    # The passages themselves are returned rather than a paraphrase assembled by string
    # concatenation, which would look authoritative without being reasoned.
    assert result.sources[0].text[:40] in result.answer


def test_answer_declines_when_nothing_is_relevant(indexed, settings):
    result = answer_question(
        "what is the airspeed velocity of an unladen swallow",
        max_distance=0.01,
        settings=settings,
        store=indexed,
    )

    assert result.sources == []
    assert "No documents matched" in result.answer
    # No model is consulted at all here. Sending an empty context to an LLM invites it to
    # answer from training data, which is the exact failure retrieval exists to prevent.
    assert result.generated is False
