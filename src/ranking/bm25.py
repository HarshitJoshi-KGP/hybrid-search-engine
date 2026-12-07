"""BM25 scorer implemented from scratch."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.index.inverted_index import InvertedIndex


@dataclass
class BM25:
    """Classic BM25 with tunable k1 and b."""

    index: InvertedIndex
    k1: float = 1.2
    b: float = 0.75

    def idf(self, term: str) -> float:
        """IDF as used by the original BM25 paper / Elasticsearch default."""
        n = self.index.df.get(term, 0)
        N = self.index.N
        # ln(1 + (N - n + 0.5) / (n + 0.5))
        return math.log(1.0 + (N - n + 0.5) / (n + 0.5))

    def score(self, query_tokens: List[str], doc_id: int) -> float:
        """Score a single document against a tokenized query."""
        score = 0.0
        doc_len = self.index.doc_length.get(doc_id, 0)
        avgdl = self.index.avg_doc_length or 1.0
        # Build tf lookup for this document once
        # (for small corpora this is fine; production would use a doc vector)
        for term in set(query_tokens):  # unique terms
            postings = self.index.get_postings(term)
            tf = 0
            for p in postings:
                if p.doc_id == doc_id:
                    tf = p.tf
                    break
            if tf == 0:
                continue
            idf = self.idf(term)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / avgdl)
            score += idf * (numerator / denominator)
        return score

    def search(
        self,
        query: str,
        top_k: int = 10,
        analyzer=None,
    ) -> List[Tuple[int, float]]:
        """Return top-k (doc_id, score) pairs sorted by descending score."""
        analyzer = analyzer or self.index.analyzer
        query_tokens = analyzer.analyze(query)
        if not query_tokens:
            return []

        # Collect candidate docs via postings union
        candidates: Dict[int, float] = {}
        for term in set(query_tokens):
            idf = self.idf(term)
            for p in self.index.get_postings(term):
                doc_id = p.doc_id
                doc_len = self.index.doc_length.get(doc_id, 0)
                avgdl = self.index.avg_doc_length or 1.0
                numerator = p.tf * (self.k1 + 1)
                denominator = p.tf + self.k1 * (1 - self.b + self.b * doc_len / avgdl)
                candidates[doc_id] = candidates.get(doc_id, 0.0) + idf * (numerator / denominator)

        ranked = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def explain(self, query: str, doc_id: int, analyzer=None) -> Dict[str, float]:
        """Per-term contribution for debugging / /explain endpoint."""
        analyzer = analyzer or self.index.analyzer
        query_tokens = analyzer.analyze(query)
        contributions: Dict[str, float] = {}
        doc_len = self.index.doc_length.get(doc_id, 0)
        avgdl = self.index.avg_doc_length or 1.0
        for term in set(query_tokens):
            postings = self.index.get_postings(term)
            tf = next((p.tf for p in postings if p.doc_id == doc_id), 0)
            if tf == 0:
                continue
            idf = self.idf(term)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / avgdl)
            contributions[term] = idf * (numerator / denominator)
        return contributions
