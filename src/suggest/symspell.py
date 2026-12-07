"""Lightweight SymSpell-style delete dictionary for typo tolerance."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Set, Tuple


def _deletes(word: str, max_distance: int) -> Set[str]:
    deletes = {word}
    for _ in range(max_distance):
        new: Set[str] = set()
        for w in deletes:
            for i in range(len(w)):
                new.add(w[:i] + w[i + 1 :])
        deletes |= new
    return deletes


class SymSpell:
    """Maps delete-variants → original terms with frequencies."""

    def __init__(self, max_distance: int = 2):
        self.max_distance = max_distance
        self._deletes: Dict[str, Set[str]] = defaultdict(set)
        self._freq: Dict[str, int] = {}

    def add(self, term: str, frequency: int = 1) -> None:
        term = term.lower()
        self._freq[term] = self._freq.get(term, 0) + frequency
        for d in _deletes(term, self.max_distance):
            self._deletes[d].add(term)

    def build_from_terms(self, terms: Iterable[Tuple[str, int]]) -> None:
        for term, freq in terms:
            self.add(term, freq)

    def lookup(self, token: str, limit: int = 5) -> List[Tuple[str, int, int]]:
        """Return (term, frequency, edit_distance) candidates."""
        token = token.lower()
        if token in self._freq:
            return [(token, self._freq[token], 0)]
        candidates: Dict[str, int] = {}
        for d in _deletes(token, self.max_distance):
            for term in self._deletes.get(d, ()):
                # Approximate distance: difference in length + residual
                dist = abs(len(term) - len(token))
                # Prefer exact delete-path matches
                candidates[term] = min(candidates.get(term, 99), max(dist, 1))
        ranked = sorted(
            ((t, self._freq.get(t, 0), dist) for t, dist in candidates.items()),
            key=lambda x: (x[2], -x[1], x[0]),
        )
        return ranked[:limit]

    def correct(self, token: str) -> str:
        hits = self.lookup(token, limit=1)
        return hits[0][0] if hits else token
