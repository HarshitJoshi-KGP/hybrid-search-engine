"""Cross-encoder reranker for top-k candidates."""

from __future__ import annotations

from typing import List, Tuple

try:
    from sentence_transformers import CrossEncoder
except ImportError:
    CrossEncoder = None


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        if CrossEncoder is None:
            raise ImportError("sentence-transformers required for reranker")
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[int, str]],
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """candidates: list of (doc_id, text). Returns (doc_id, score) sorted desc."""
        if not candidates:
            return []
        pairs = [(query, text) for _, text in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(
            zip((d for d, _ in candidates), scores, strict=False),
            key=lambda x: float(x[1]),
            reverse=True,
        )
        return [(int(d), float(s)) for d, s in ranked[:top_k]]
