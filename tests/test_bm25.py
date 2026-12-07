"""Unit tests for BM25, inverted index, analyzer, fusion, metrics, trie."""

import math

import pytest

from src.analysis.analyzer import SimpleAnalyzer
from src.eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from src.index.inverted_index import InvertedIndex
from src.ranking.bm25 import BM25
from src.ranking.fusion import reciprocal_rank_fusion
from src.suggest.trie import Trie


def build_tiny_index():
    analyzer = SimpleAnalyzer(remove_stopwords=False, stem=False)
    idx = InvertedIndex(analyzer=analyzer)
    docs = {
        0: "the quick brown fox",
        1: "the lazy dog",
        2: "the quick dog jumps",
        3: "brown fox jumps high",
    }
    for doc_id, text in docs.items():
        idx.add_document(doc_id, text)
    idx.finalize()
    return idx


def test_index_basics():
    idx = build_tiny_index()
    assert idx.N == 4
    assert idx.df["quick"] == 2
    assert idx.df["fox"] == 2
    assert len(idx.get_postings("the")) == 3


def test_bm25_scores_positive():
    idx = build_tiny_index()
    bm25 = BM25(idx, k1=1.2, b=0.75)
    results = bm25.search("quick fox", top_k=4)
    assert len(results) > 0
    top_doc, top_score = results[0]
    assert top_score > 0
    assert top_doc in (0, 3)


def test_compression_roundtrip():
    idx = build_tiny_index()
    for term in idx.terms():
        raw = idx.get_postings(term)
        compressed = idx.compress_postings(term)
        restored = idx.decompress_postings(compressed)
        assert [(p.doc_id, p.tf) for p in restored] == [(p.doc_id, p.tf) for p in raw]


def test_idf_formula():
    idx = build_tiny_index()
    bm25 = BM25(idx)
    n, N = 3, 4
    expected = math.log(1 + (N - n + 0.5) / (n + 0.5))
    assert abs(bm25.idf("the") - expected) < 1e-9


def test_duplicate_doc_id_replaces():
    idx = build_tiny_index()
    assert idx.N == 4
    idx.add_document(0, "brand new content only", replace=True)
    idx.finalize()
    # old tokens of doc 0 should be gone
    fox_docs = {p.doc_id for p in idx.get_postings("fox")}
    assert 0 not in fox_docs
    assert idx.N == 4


def test_duplicate_doc_id_reject():
    idx = build_tiny_index()
    with pytest.raises(ValueError):
        idx.add_document(0, "x", replace=False)


def test_finalize_idempotent():
    idx = build_tiny_index()
    df1 = dict(idx.df)
    idx.finalize()
    assert idx.df == df1


def test_unicode_analyzer():
    a = SimpleAnalyzer(remove_stopwords=False, stem=False)
    tokens = a.analyze("café naïve résumé")
    assert "café" in tokens
    assert "naïve" in tokens
    assert "résumé" in tokens


def test_trie_frequency_sums_and_cache_invalidation():
    t = Trie(max_completions=5)
    t.insert("apple", 2)
    t.insert("apricot", 1)
    t.insert("banana", 5)
    t.build_caches()
    assert t.suggest("ap")[0][0] == "apple"
    # Second insert should SUM frequency
    t.insert("apple", 10)
    # Cache invalidated – live suggest should see new frequency
    suggestions = t.suggest("ap")
    apple = next(s for s in suggestions if s[0] == "apple")
    assert apple[1] == 12


def test_fusion_rrf():
    r1 = [(1, 10.0), (2, 5.0), (3, 1.0)]
    r2 = [(2, 9.0), (1, 4.0), (4, 1.0)]
    fused = reciprocal_rank_fusion([r1, r2], k=60, top_k=4)
    # doc 1 and 2 should rank highest
    top_ids = [d for d, _ in fused[:2]]
    assert set(top_ids) == {1, 2}


def test_metrics_hand_computed():
    relevant = {"d1", "d3"}
    retrieved = ["d2", "d1", "d4", "d3"]
    assert recall_at_k(relevant, retrieved, 2) == 0.5  # only d1 in top-2
    assert mrr_at_k(relevant, retrieved, 10) == 0.5    # first hit at rank 2
    # nDCG@4: rel = [0,1,0,1]
    # DCG = 0 + 1/log2(3) + 0 + 1/log2(5)
    # ideal = 1/log2(2) + 1/log2(3)
    ndcg = ndcg_at_k(relevant, retrieved, 4)
    assert 0.0 < ndcg <= 1.0
