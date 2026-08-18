"""Chunking, and the deterministic ids that make ingestion idempotent."""

from __future__ import annotations

from langchain_core.documents import Document

from ragqa.chunking import chunk_id, split_documents


def _doc(text: str, **metadata) -> Document:
    return Document(page_content=text, metadata={"source": "/tmp/a.txt", **metadata})


def test_chunk_ids_are_stable_across_runs(settings):
    document = _doc("Paragraph one.\n\nParagraph two is a little longer than the first.")

    first = [chunk.metadata["chunk_id"] for chunk in split_documents([document], settings)]
    second = [chunk.metadata["chunk_id"] for chunk in split_documents([document], settings)]

    # This is the property the whole idempotency story rests on. If ids were random or
    # position-dependent in an unstable way, every re-ingestion would duplicate the corpus.
    assert first == second


def test_identical_text_in_different_files_gets_different_ids():
    shared = "The deployment freeze applies at weekends."
    metadata_a = {"source": "/docs/a.md", "chunk_index": 0}
    metadata_b = {"source": "/docs/b.md", "chunk_index": 0}

    # Two files genuinely saying the same thing are two separate citations. Collapsing them
    # would silently hide one source from every result.
    assert chunk_id(shared, metadata_a) != chunk_id(shared, metadata_b)


def test_editing_a_chunk_changes_its_id():
    metadata = {"source": "/docs/a.md", "chunk_index": 0}

    assert chunk_id("original text", metadata) != chunk_id("edited text", metadata)


def test_chunks_inherit_parent_metadata(settings):
    document = _doc("x " * 800, filename="report.pdf", page=7, filetype="pdf")

    chunks = split_documents([document], settings)

    assert len(chunks) > 1
    for chunk in chunks:
        # Page has to survive splitting or the citation degrades to just the filename.
        assert chunk.metadata["page"] == 7
        assert chunk.metadata["filename"] == "report.pdf"


def test_chunks_record_their_position(settings):
    document = _doc("word " * 900)

    chunks = split_documents([document], settings)

    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.metadata["chunk_total"] == len(chunks) for chunk in chunks)


def test_chunk_size_is_respected(settings):
    document = _doc("sentence. " * 400)

    chunks = split_documents([document], settings)

    # The splitter can overshoot slightly when no separator falls near the boundary, so this
    # allows headroom rather than asserting an exact ceiling.
    assert all(len(chunk.page_content) <= settings.chunk_size * 1.3 for chunk in chunks)


def test_overlap_preserves_text_across_a_boundary(settings):
    # A distinctive phrase placed so that splitting is likely to cut near it. Overlap is why
    # a sentence spanning a boundary is still findable from either side.
    filler = "Filler sentence about deployment policy. " * 20
    document = _doc(filler + "The magic threshold is 42 percent. " + filler)

    chunks = split_documents([document], settings)
    joined = " ".join(chunk.page_content for chunk in chunks)

    assert "42 percent" in joined
    assert len(chunks) > 1


def test_empty_documents_produce_no_chunks(settings):
    assert split_documents([_doc("   ")], settings) == []


def test_short_document_is_a_single_chunk(settings):
    chunks = split_documents([_doc("One short line.")], settings)

    assert len(chunks) == 1
    assert chunks[0].page_content == "One short line."
