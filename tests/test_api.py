"""API tests (BM25-only mode, no model downloads)."""

import os

import pytest
from fastapi.testclient import TestClient

os.environ["DISABLE_MODELS"] = "1"
os.environ.pop("SEARCH_DATASET", None)
os.environ.pop("SEARCH_CORPUS_JSONL", None)

from src.api.main import app  # noqa: E402


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["docs"] == 8
    assert r["dense"] is False and r["reranker"] is False


def test_search_bm25_ranks_relevant_doc_first(client):
    r = client.get("/search", params={"q": "BM25 ranking function", "mode": "bm25", "top_k": 3}).json()
    assert r["results"][0]["doc_id"] == 2
    assert r["effective_mode"] == "bm25"


def test_hybrid_degrades_explicitly_without_dense(client):
    r = client.get("/search", params={"q": "nearest neighbor", "mode": "hybrid"}).json()
    assert r["mode"] == "hybrid" and r["effective_mode"] == "bm25"
    assert r["results"][0]["doc_id"] == 4


def test_dense_mode_unavailable_returns_503(client):
    assert client.get("/search", params={"q": "x", "mode": "dense"}).status_code == 503


def test_cache_hit_on_repeat(client):
    params = {"q": "protein nutrition", "mode": "bm25"}
    assert client.get("/search", params=params).json()["cache_hit"] is False
    assert client.get("/search", params=params).json()["cache_hit"] is True


def test_index_updates_search_and_invalidates_cache(client):
    params = {"q": "zebra migration patterns", "mode": "bm25"}
    assert client.get("/search", params=params).json()["results"] == []
    r = client.post("/index", json={"doc_id": 100, "text": "Zebra migration patterns across the savanna"})
    assert r.json()["status"] == "indexed"
    after = client.get("/search", params=params).json()
    assert after["cache_hit"] is False  # cache was cleared by /index
    assert after["results"][0]["doc_id"] == 100


def test_index_replace_existing_doc(client):
    r = client.post("/index", json={"doc_id": 6, "text": "Quantum computing hardware error correction"})
    assert r.json()["status"] == "replaced"
    hit = client.get("/search", params={"q": "quantum error correction", "mode": "bm25"}).json()
    assert hit["results"][0]["doc_id"] == 6
    old = client.get("/search", params={"q": "satellite imagery", "mode": "bm25"}).json()
    assert all(x["doc_id"] != 6 for x in old["results"])


def test_suggest_prefix_and_typo(client):
    assert any(s.startswith("rank") for s in client.get("/suggest", params={"prefix": "ran"}).json()["suggestions"])
    typo = client.get("/suggest", params={"prefix": "rankng"}).json()["suggestions"]
    assert "ranking" in typo


def test_explain_and_404(client):
    r = client.get("/explain", params={"q": "bm25 ranking", "doc_id": 2}).json()
    assert r["total"] > 0 and r["contributions"]
    assert client.get("/explain", params={"q": "x", "doc_id": 999}).status_code == 404


def test_boolean_and_phrase(client):
    r = client.get("/boolean", params={"must": "search", "must_not": "dense"}).json()
    assert r["count"] >= 1
    assert all("dense" not in x["snippet"].lower() for x in r["results"])
    p = client.get("/boolean", params={"phrase": "hybrid search"}).json()
    assert [x["doc_id"] for x in p["results"]] == [3]


def test_metrics_endpoint(client):
    client.get("/search", params={"q": "ranking", "mode": "bm25"})
    assert client.get("/metrics").status_code == 200
