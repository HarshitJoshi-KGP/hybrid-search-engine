"""Parameter sweeps and ablations on a loaded EvalDataset."""

from __future__ import annotations

from typing import List

from src.analysis.analyzer import SimpleAnalyzer
from src.eval.datasets import EvalDataset
from src.eval.metrics import aggregate_metrics
from src.index.inverted_index import InvertedIndex
from src.ranking.bm25 import BM25
from src.ranking.fusion import reciprocal_rank_fusion, weighted_fusion


def _build(corpus, stem=False, stopwords=True, k1=1.2, b=0.75):
    analyzer = SimpleAnalyzer(remove_stopwords=stopwords, stem=stem)
    idx = InvertedIndex(analyzer=analyzer)
    id_map = {}
    for i, (did, text) in enumerate(corpus.items()):
        id_map[i] = did
        idx.add_document(i, text)
    idx.finalize()
    return BM25(idx, k1=k1, b=b), id_map


def _eval_bm25(bm25, id_map, queries, qrels, top_k=10):
    results = {}
    for qid, qtext in queries.items():
        ranked = bm25.search(qtext, top_k=top_k)
        results[qid] = [id_map[d] for d, _ in ranked]
    return aggregate_metrics(qrels, results)


def grid_k1_b(ds: EvalDataset, k1_values=None, b_values=None) -> List[dict]:
    k1_values = k1_values or [0.9, 1.2, 1.5, 2.0]
    b_values = b_values or [0.4, 0.75, 1.0]
    rows = []
    for k1 in k1_values:
        for b in b_values:
            bm25, id_map = _build(ds.corpus, k1=k1, b=b)
            m = _eval_bm25(bm25, id_map, ds.queries, ds.qrels)
            rows.append({"k1": k1, "b": b, **m})
    return rows


def ablation_stem_stop(ds: EvalDataset) -> List[dict]:
    rows = []
    for stem in (False, True):
        for stop in (True, False):
            bm25, id_map = _build(ds.corpus, stem=stem, stopwords=stop)
            m = _eval_bm25(bm25, id_map, ds.queries, ds.qrels)
            rows.append({"stem": stem, "stopwords": stop, **m})
    return rows


def sweep_rrf_k(bm25_scored, dense_scored, qrels, k_values=None) -> List[dict]:
    k_values = k_values or [10, 30, 60, 100]
    rows = []
    for k in k_values:
        results = {}
        for qid in bm25_scored:
            fused = reciprocal_rank_fusion(
                [bm25_scored[qid], dense_scored.get(qid, [])], k=k, top_k=10
            )
            results[qid] = [d for d, _ in fused]
        m = aggregate_metrics(qrels, results)
        rows.append({"rrf_k": k, **m})
    return rows


def sweep_alpha(bm25_scored, dense_scored, qrels, alphas=None) -> List[dict]:
    alphas = alphas or [0.0, 0.25, 0.5, 0.75, 1.0]
    rows = []
    for a in alphas:
        results = {}
        for qid in bm25_scored:
            fused = weighted_fusion(
                bm25_scored[qid], dense_scored.get(qid, []), alpha=a, top_k=10
            )
            results[qid] = [d for d, _ in fused]
        m = aggregate_metrics(qrels, results)
        rows.append({"alpha": a, **m})
    return rows


def error_analysis(bm25_results, dense_results, qrels, queries, n=5):
    """Return queries where BM25 wins vs dense wins (by reciprocal rank)."""
    from src.eval.metrics import mrr_at_k

    bm25_wins, dense_wins = [], []
    for qid, relevant in qrels.items():
        b = mrr_at_k(relevant, bm25_results.get(qid, []), 10)
        d = mrr_at_k(relevant, dense_results.get(qid, []), 10)
        entry = {
            "qid": qid,
            "query": queries.get(qid, ""),
            "bm25_mrr": b,
            "dense_mrr": d,
            "relevant": sorted(relevant),
            "bm25_top": bm25_results.get(qid, [])[:3],
            "dense_top": dense_results.get(qid, [])[:3],
        }
        if b > d:
            bm25_wins.append(entry)
        elif d > b:
            dense_wins.append(entry)
    bm25_wins.sort(key=lambda x: x["bm25_mrr"] - x["dense_mrr"], reverse=True)
    dense_wins.sort(key=lambda x: x["dense_mrr"] - x["bm25_mrr"], reverse=True)
    return bm25_wins[:n], dense_wins[:n]
