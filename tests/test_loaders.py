"""Loader behaviour, especially the provenance a citation depends on."""

from __future__ import annotations

import pytest

from ragqa.loaders import (
    SUPPORTED_SUFFIXES,
    UnsupportedFormatError,
    discover,
    file_fingerprint,
    load_csv,
    load_file,
    load_text,
)


def test_csv_yields_one_document_per_row(corpus):
    documents = load_csv(corpus / "revenue.csv")

    # Per row, not per file: one vector for a whole spreadsheet represents the average of
    # everything in it and matches nothing specifically.
    assert len(documents) == 3


def test_csv_row_numbers_match_the_file(corpus):
    documents = load_csv(corpus / "revenue.csv")

    # Row 1 is the header, so data starts at 2. These numbers are what a citation shows a
    # user, so they have to line up with what they would see opening the file.
    assert [doc.metadata["row"] for doc in documents] == [2, 3, 4]


def test_csv_rows_are_rendered_as_labelled_fields(corpus):
    documents = load_csv(corpus / "revenue.csv")

    # "region: North" carries meaning to an embedding model that ",North," does not.
    assert "region: North" in documents[0].page_content
    assert "revenue: 412.5" in documents[0].page_content


def test_csv_respects_a_row_limit(corpus):
    assert len(load_csv(corpus / "revenue.csv", max_rows=2)) == 2


def test_csv_with_only_a_header_yields_nothing(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("a,b,c\n", encoding="utf-8")

    assert load_csv(path) == []


def test_text_loader_records_source_metadata(corpus):
    documents = load_text(corpus / "notes.txt")

    assert len(documents) == 1
    metadata = documents[0].metadata
    assert metadata["filename"] == "notes.txt"
    assert metadata["filetype"] == "txt"
    assert len(metadata["file_hash"]) == 64


def test_empty_file_yields_no_documents(tmp_path):
    path = tmp_path / "blank.txt"
    path.write_text("   \n\n", encoding="utf-8")

    # Emitting an empty document would put a meaningless vector in the index, which
    # dilutes every similarity score it competes in.
    assert load_text(path) == []


def test_unsupported_format_is_rejected_by_name(tmp_path):
    path = tmp_path / "archive.zip"
    path.write_bytes(b"PK\x03\x04")

    with pytest.raises(UnsupportedFormatError) as excinfo:
        load_file(path)

    # The error names the file and lists what is supported, because this surfaces to a user
    # ingesting a folder and "unsupported format" alone does not tell them which file.
    assert "archive.zip" in str(excinfo.value)
    assert "csv" in str(excinfo.value)


def test_missing_file_raises_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_file(tmp_path / "nope.txt")


def test_fingerprint_is_content_addressed(tmp_path):
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("identical", encoding="utf-8")
    second.write_text("identical", encoding="utf-8")

    # Same content, different names and different mtimes: the hash must match, which is
    # what stops a copied or freshly checked-out corpus from being re-ingested wholesale.
    assert file_fingerprint(first) == file_fingerprint(second)

    second.write_text("different", encoding="utf-8")
    assert file_fingerprint(first) != file_fingerprint(second)


def test_discover_finds_supported_files_in_a_stable_order(corpus):
    found = list(discover(corpus))

    assert [path.name for path in found] == ["notes.txt", "policy.md", "revenue.csv"]


def test_discover_skips_hidden_directories(corpus):
    hidden = corpus / ".git"
    hidden.mkdir()
    (hidden / "config.txt").write_text("not a document", encoding="utf-8")

    assert all(".git" not in str(path) for path in discover(corpus))


def test_discover_ignores_unsupported_extensions(corpus):
    (corpus / "image.png").write_bytes(b"\x89PNG")

    assert all(path.suffix in SUPPORTED_SUFFIXES for path in discover(corpus))


def test_discover_accepts_a_single_file(corpus):
    assert [path.name for path in discover(corpus / "notes.txt")] == ["notes.txt"]
