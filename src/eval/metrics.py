"""Information retrieval metrics: Recall@k, MRR@k, nDCG@k."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Set


def recall_at_k(relevant: Set[str], retrieved: Sequence[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = retrieved[:k]
    hits = sum(1 for d in top if d in relevant)
    return hits / len(relevant)


def mrr_at_k(relevant: Set[str], retrieved: Sequence[str], k: int) -> float:
    for i, d in enumerate(retrieved[:k], start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    score = 0.0
    for i, rel in enumerate(relevances[:k], start=1):
        score += rel / math.log2(i + 1)
    return score


def ndcg_at_k(relevant: Set[str], retrieved: Sequence[str], k: int) -> float:
    """Binary relevance nDCG."""
    relevances = [1.0 if d in relevant else 0.0 for d in retrieved[:k]]
    dcg = dcg_at_k(relevances, k)
    ideal = dcg_at_k([1.0] * min(len(relevant), k), k)
    if ideal == 0:
        return 0.0
    return dcg / ideal


def aggregate_metrics(
    qrels: Dict[str, Set[str]],  # query_id → set of relevant doc_ids
    results: Dict[str, List[str]],  # query_id → ranked list of doc_ids
    k_values: Sequence[int] = (10, 100),
) -> Dict[str, float]:
    """Compute mean metrics over a set of queries."""
    metrics: Dict[str, List[float]] = {
        f"recall@{k}": [] for k in k_values
    }
    metrics["mrr@10"] = []
    metrics["ndcg@10"] = []

    for qid, relevant in qrels.items():
        retrieved = results.get(qid, [])
        for k in k_values:
            metrics[f"recall@{k}"].append(recall_at_k(relevant, retrieved, k))
        metrics["mrr@10"].append(mrr_at_k(relevant, retrieved, 10))
        metrics["ndcg@10"].append(ndcg_at_k(relevant, retrieved, 10))

    return {name: (sum(vals) / len(vals) if vals else 0.0) for name, vals in metrics.items()}
