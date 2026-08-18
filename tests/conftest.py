"""Shared fixtures.

Most tests use a deterministic stand-in for the embedding model rather than the real one.
That is a deliberate choice, not a shortcut: a test asserting "a distance ceiling of 0.3
excludes this passage" needs the distances to be predictable, and a real transformer's
output is not something to hard-code expectations against - the same test would then break
on a model upgrade for reasons unrelated to the code under test.

The real model is exercised separately in test_real_embeddings.py, so the integration is
still covered.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from ragqa.config import Settings, reset_settings
from ragqa.store import build_store

DIMENSIONS = 96


class DeterministicEmbeddings(Embeddings):
    """A bag-of-words hash embedding: same input gives the same vector, always.

    Words are hashed into buckets and the vector is L2-normalised, so texts sharing
    vocabulary land closer together under cosine distance. That is enough structure for
    threshold and ranking assertions to mean something, while staying instant and exactly
    reproducible.
    """

    def _vector(self, text: str) -> list[float]:
        buckets = [0.0] * DIMENSIONS
        for token in text.lower().split():
            cleaned = "".join(ch for ch in token if ch.isalnum())
            if not cleaned:
                continue
            index = int(hashlib.md5(cleaned.encode()).hexdigest(), 16) % DIMENSIONS
            buckets[index] += 1.0

        norm = math.sqrt(sum(value * value for value in buckets))
        if norm == 0:
            # A zero vector has no direction, so cosine distance against it is undefined
            # and Chroma's behaviour would be implementation-defined. Anchor it instead.
            buckets[0] = 1.0
            norm = 1.0
        return [value / norm for value in buckets]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch, tmp_path):
    """Point every test at its own store and clear cached settings.

    Autouse because a leaked persist directory between tests is the kind of failure that
    only appears when the suite is run in a different order.
    """
    monkeypatch.delenv("RAGQA_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RAGQA_CHROMA_HOST", raising=False)
    reset_settings()
    yield
    reset_settings()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path / "docs",
        persist_dir=tmp_path / "chroma",
        collection="test",
        chunk_size=400,
        chunk_overlap=60,
        top_k=5,
        max_distance=2.0,  # permissive by default; individual tests tighten it
    )


@pytest.fixture
def embeddings() -> DeterministicEmbeddings:
    return DeterministicEmbeddings()


@pytest.fixture
def store(settings, embeddings):
    return build_store(settings=settings, embeddings=embeddings)


@pytest.fixture
def corpus(tmp_path) -> Path:
    """A small multi-format corpus written to disk."""
    root = tmp_path / "docs"
    root.mkdir(parents=True, exist_ok=True)

    (root / "policy.md").write_text(
        "# Deployment policy\n\n"
        "Production deploys require a passing pipeline and one approving review.\n"
        "Deploys are frozen at weekends except for incident remediation.\n",
        encoding="utf-8",
    )
    (root / "notes.txt").write_text(
        "The checkout service targets a p99 latency of 400 milliseconds.\n"
        "Availability target is 99.95 percent measured monthly.\n",
        encoding="utf-8",
    )
    (root / "revenue.csv").write_text(
        "quarter,region,revenue\n"
        "Q1,North,412.5\n"
        "Q2,North,455.0\n"
        "Q3,South,377.4\n",
        encoding="utf-8",
    )
    return root
