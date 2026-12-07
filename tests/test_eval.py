"""Tests for metrics, fusion, dataset loader, and search pipeline."""

from src.analysis.analyzer import SimpleAnalyzer
from src.eval.datasets import load_toy
from src.eval.metrics import aggregate_metrics, mrr_at_k, ndcg_at_k, recall_at_k
from src.index.inverted_index import InvertedIndex
from src.ranking.bm25 import BM25
from src.ranking.fusion import min_max_normalize, reciprocal_rank_fusion, weighted_fusion


def test_toy_dataset_loads():
    ds = load_toy()
    assert len(ds.corpus) >= 5
    assert len(ds.queries) >= 3
    assert all(ds.qrels[q] for q in ds.queries)


def test_metrics_known_values():
    relevant = {"a", "c"}
    retrieved = ["b", "a", "d", "c"]
    assert recall_at_k(relevant, retrieved, 2) == 0.5
    assert mrr_at_k(relevant, retrieved, 10) == 0.5
    assert 0 < ndcg_at_k(relevant, retrieved, 4) <= 1.0


def test_aggregate_metrics():
    qrels = {"q1": {"d1", "d2"}, "q2": {"d3"}}
    results = {"q1": ["d1", "d9", "d2"], "q2": ["d3", "d1"]}
    m = aggregate_metrics(qrels, results)
    assert m["recall@10"] == 1.0
    assert m["mrr@10"] == 1.0


def test_rrf_prefers_consensus():
    r1 = [(1, 10.0), (2, 5.0), (3, 1.0)]
    r2 = [(2, 9.0), (1, 4.0), (4, 1.0)]
    fused = reciprocal_rank_fusion([r1, r2], k=60, top_k=4)
    assert {d for d, _ in fused[:2]} == {1, 2}


def test_weighted_fusion_alpha():
    bm25 = [(1, 10.0), (2, 1.0)]
    dense = [(2, 10.0), (1, 1.0)]
    # alpha=1 → pure bm25 order
    fused = weighted_fusion(bm25, dense, alpha=1.0, top_k=2)
    assert fused[0][0] == 1
    fused = weighted_fusion(bm25, dense, alpha=0.0, top_k=2)
    assert fused[0][0] == 2


def test_min_max_normalize_constant():
    assert min_max_normalize({1: 5.0, 2: 5.0}) == {1: 1.0, 2: 1.0}


def test_end_to_end_bm25_on_toy():
    ds = load_toy()
    analyzer = SimpleAnalyzer(remove_stopwords=True, stem=False)
    idx = InvertedIndex(analyzer=analyzer)
    id_map = {}
    for i, (did, text) in enumerate(ds.corpus.items()):
        id_map[i] = did
        idx.add_document(i, text)
    idx.finalize()
    bm25 = BM25(idx)

    results = {}
    for qid, qtext in ds.queries.items():
        ranked = bm25.search(qtext, top_k=10)
        results[qid] = [id_map[d] for d, _ in ranked]

    m = aggregate_metrics(ds.qrels, results)
    # On the hand-labeled toy set BM25 should get decent MRR
    assert m["mrr@10"] >= 0.5
    assert m["ndcg@10"] > 0.0


def test_compression_ratio_positive():
    ds = load_toy()
    idx = InvertedIndex(analyzer=SimpleAnalyzer(remove_stopwords=False))
    for i, text in enumerate(ds.corpus.values()):
        idx.add_document(i, text)
    idx.finalize()
    raw = idx.index_size_bytes(False)
    comp = idx.index_size_bytes(True)
    assert comp > 0
    assert raw > 0
