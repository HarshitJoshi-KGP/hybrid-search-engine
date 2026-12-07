"""Hybrid fusion: Reciprocal Rank Fusion and weighted score fusion."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def reciprocal_rank_fusion(
    rankings: Sequence[List[Tuple[int, float]]],
    k: int = 60,
    top_k: int = 50,
) -> List[Tuple[int, float]]:
    """RRF: score(d) = Σ 1 / (k + rank_i(d))

    rankings: list of ranked lists, each is [(doc_id, score), ...] already sorted desc.
    """
    rrf_scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def min_max_normalize(scores: Dict[int, float]) -> Dict[int, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return {d: 1.0 for d in scores}
    return {d: (s - lo) / (hi - lo) for d, s in scores.items()}


def weighted_fusion(
    bm25_ranking: List[Tuple[int, float]],
    dense_ranking: List[Tuple[int, float]],
    alpha: float = 0.5,
    top_k: int = 50,
) -> List[Tuple[int, float]]:
    """alpha * normalized_bm25 + (1 - alpha) * normalized_dense."""
    bm25_scores = {d: s for d, s in bm25_ranking}
    dense_scores = {d: s for d, s in dense_ranking}
    bm25_norm = min_max_normalize(bm25_scores)
    dense_norm = min_max_normalize(dense_scores)

    all_docs = set(bm25_norm) | set(dense_norm)
    fused: Dict[int, float] = {}
    for d in all_docs:
        fused[d] = alpha * bm25_norm.get(d, 0.0) + (1 - alpha) * dense_norm.get(d, 0.0)

    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]
