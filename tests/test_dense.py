"""Dense retriever tests using a fake embedding model (no downloads)."""

import hashlib

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

import src.dense.embedder as emb  # noqa: E402

DIM = 32


class FakeModel:
    def __init__(self, *_a, **_k):
        pass

    def get_sentence_embedding_dimension(self):
        return DIM

    def encode(self, texts, **_k):
        out = []
        for t in texts:
            seed = int(hashlib.md5(t.encode()).hexdigest()[:8], 16)
            out.append(np.random.default_rng(seed).standard_normal(DIM))
        return np.array(out, dtype=np.float32)


@pytest.fixture(autouse=True)
def _fake(monkeypatch):
    monkeypatch.setattr(emb, "SentenceTransformer", FakeModel)


DOCS = [f"document number {i} about topic {i * 7}" for i in range(300)]


@pytest.mark.parametrize("index_type", ["flat", "hnsw", "ivf"])
def test_self_retrieval_and_score_direction(index_type):
    r = emb.DenseRetriever(index_type=index_type)
    r.index_documents(list(range(len(DOCS))), DOCS)
    res = r.search(DOCS[42], top_k=5)
    assert res[0][0] == 42
    assert res[0][1] == pytest.approx(1.0, abs=1e-3)  # inner product on unit vectors, higher = better
    scores = [s for _, s in res]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("index_type", ["flat", "hnsw"])
def test_add_documents_incremental(index_type):
    r = emb.DenseRetriever(index_type=index_type)
    r.index_documents(list(range(50)), DOCS[:50])
    r.add_documents([999], ["a brand new document about zebras"])
    assert r.search("a brand new document about zebras", top_k=1)[0][0] == 999
