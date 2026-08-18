"""The HTTP surface.

Dependencies are overridden rather than letting the app's lifespan build a real store, so
these tests exercise routing, validation and response shape without downloading a model.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ragqa.api import app, settings_dep, store_dep
from ragqa.ingest import ingest_path


@pytest.fixture
def client(corpus, settings, store):
    ingest_path(corpus, settings=settings, store=store)
    app.dependency_overrides[store_dep] = lambda: store
    app.dependency_overrides[settings_dep] = lambda: settings
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def empty_client(settings, store):
    app.dependency_overrides[store_dep] = lambda: store
    app.dependency_overrides[settings_dep] = lambda: settings
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_reports_index_size(client):
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["chunks_indexed"] > 0
    assert body["warning"] is None


def test_health_warns_when_the_index_is_empty(empty_client):
    body = empty_client.get("/health").json()

    # The most common "the API returns nothing" report is an empty index, so it is stated
    # rather than left to be inferred from a zero.
    assert body["chunks_indexed"] == 0
    assert "empty" in body["warning"]


def test_stats_exposes_the_active_retrieval_parameters(client):
    body = client.get("/stats").json()

    assert body["chunk_size"] == 400
    assert body["default_top_k"] == 5
    assert body["generation_enabled"] is False
    assert body["mode"] == "embedded"


def test_query_returns_an_answer_with_sources(client):
    body = client.post("/query", json={"question": "what is the deployment policy?"}).json()

    assert body["source_count"] > 0
    assert body["sources"][0]["citation"]
    assert body["answer"]


def test_query_reports_its_own_latency(client):
    body = client.post("/query", json={"question": "revenue"}).json()

    assert body["took_ms"] >= 0


def test_query_honours_top_k(client):
    body = client.post("/query", json={"question": "revenue", "top_k": 2}).json()

    assert body["source_count"] <= 2


def test_query_honours_the_distance_ceiling(client):
    body = client.post(
        "/query",
        json={"question": "completely unrelated subject matter", "max_distance": 0.01},
    ).json()

    assert body["source_count"] == 0


def test_query_can_skip_answer_generation(client):
    body = client.post(
        "/query", json={"question": "revenue", "include_answer": False}
    ).json()

    assert body["answer"] is None
    assert body["source_count"] > 0


def test_query_filters_by_filetype(client):
    body = client.post("/query", json={"question": "revenue", "filetype": "csv"}).json()

    assert body["source_count"] > 0
    assert all(source["filetype"] == "csv" for source in body["sources"])


def test_empty_question_is_rejected(client):
    assert client.post("/query", json={"question": ""}).status_code == 422


def test_out_of_range_top_k_is_rejected(client):
    assert client.post("/query", json={"question": "x", "top_k": 500}).status_code == 422


def test_search_endpoint_returns_ranked_results(client):
    body = client.get("/search", params={"q": "latency target", "top_k": 3}).json()

    assert body["result_count"] > 0
    scores = [result["score"] for result in body["results"]]
    assert scores == sorted(scores, reverse=True)


def test_ingest_endpoint_reports_what_it_did(empty_client, corpus):
    response = empty_client.post("/ingest", json={"path": str(corpus)})

    assert response.status_code == 202
    body = response.json()
    assert body["files_read"] == 3
    assert body["chunks_written"] > 0
    assert body["chunks_indexed_total"] == body["chunks_written"]


def test_ingest_endpoint_is_idempotent(empty_client, corpus):
    empty_client.post("/ingest", json={"path": str(corpus)})
    body = empty_client.post("/ingest", json={"path": str(corpus)}).json()

    assert body["chunks_written"] == 0
    assert body["chunks_skipped"] > 0


def test_ingest_rejects_a_path_that_does_not_exist(empty_client):
    response = empty_client.post("/ingest", json={"path": "/nonexistent/place"})

    assert response.status_code == 400
    assert "does not exist" in response.json()["detail"]
