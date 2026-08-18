"""Ingestion: idempotency, failure isolation, and honest reporting."""

from __future__ import annotations

from ragqa.ingest import ingest_path
from ragqa.store import collection_size


def test_ingestion_indexes_a_multi_format_corpus(corpus, settings, store):
    report = ingest_path(corpus, settings=settings, store=store)

    assert report.files_seen == 3
    assert report.files_read == 3
    assert report.files_failed == 0
    assert report.chunks_written > 0
    assert collection_size(store) == report.chunks_written


def test_re_ingesting_an_unchanged_corpus_writes_nothing(corpus, settings, store):
    first = ingest_path(corpus, settings=settings, store=store)
    size_after_first = collection_size(store)

    second = ingest_path(corpus, settings=settings, store=store)

    # The property that matters most in this module. Without it, every re-run multiplies the
    # index and duplicate chunks crowd distinct sources out of the top k.
    assert second.chunks_written == 0
    assert second.chunks_skipped == first.chunks_written
    assert collection_size(store) == size_after_first


def test_editing_one_file_reindexes_only_that_file(corpus, settings, store):
    ingest_path(corpus, settings=settings, store=store)
    baseline = collection_size(store)

    (corpus / "notes.txt").write_text(
        "The checkout service now targets a p99 latency of 250 milliseconds.\n",
        encoding="utf-8",
    )
    report = ingest_path(corpus, settings=settings, store=store)

    assert report.chunks_written >= 1
    assert report.chunks_skipped >= 1
    # The old chunk is not removed - its id no longer appears in the corpus but nothing
    # deletes it. Documented here as known behaviour rather than left as a surprise; see
    # the README's limitations section.
    assert collection_size(store) > baseline


def test_an_unreadable_file_does_not_abort_the_run(corpus, settings, store):
    # A real shared folder contains at least one of these. Aborting on the first means
    # nothing gets indexed at all.
    (corpus / "broken.pdf").write_bytes(b"not really a pdf")

    report = ingest_path(corpus, settings=settings, store=store)

    assert report.files_failed == 1
    assert report.files_read == 3
    assert report.chunks_written > 0
    assert any("broken.pdf" in name for name, _ in report.failures)


def test_failures_carry_a_reason(corpus, settings, store):
    (corpus / "broken.pdf").write_bytes(b"not really a pdf")

    report = ingest_path(corpus, settings=settings, store=store)

    _, message = next(entry for entry in report.failures if "broken.pdf" in entry[0])
    assert message  # a bare failure list is not actionable


def test_a_file_with_no_extractable_text_is_reported_not_silently_dropped(
    corpus, settings, store
):
    (corpus / "blank.txt").write_text("\n\n   \n", encoding="utf-8")

    report = ingest_path(corpus, settings=settings, store=store)

    # Not a failure, but the user expected it to be searchable, so silence would be the
    # most confusing possible outcome.
    assert any("blank.txt" in name for name, _ in report.failures)
    assert report.files_failed == 0


def test_ingesting_an_empty_directory_is_not_an_error(tmp_path, settings, store):
    empty = tmp_path / "nothing"
    empty.mkdir()

    report = ingest_path(empty, settings=settings, store=store)

    assert report.files_seen == 0
    assert report.chunks_written == 0
    assert report.succeeded


def test_ingesting_a_single_file_works(corpus, settings, store):
    report = ingest_path(corpus / "revenue.csv", settings=settings, store=store)

    assert report.files_read == 1
    assert report.chunks_written == 3  # one chunk per CSV row
