"""Pluggable text analyzers for the hybrid search engine."""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from typing import List, Optional, Set

# Minimal English stopwords (configurable)
DEFAULT_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "must", "shall", "can",
    "this", "that", "these", "those", "i", "you", "he", "she", "it", "we",
    "they", "what", "which", "who", "whom", "whose", "where", "when", "why",
    "how", "all", "each", "every", "both", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "just", "also",
}


class Analyzer(ABC):
    """Base analyzer interface. Swap implementations for ablation studies."""

    @abstractmethod
    def analyze(self, text: str) -> List[str]:
        """Tokenize and normalize a piece of text into terms."""
        ...


class SimpleAnalyzer(Analyzer):
    """Unicode-aware analyzer: NFKC + lowercase + letter/number tokens.

    Keeps non-ASCII letters (e.g. "café" → ["café"]) instead of stripping them.
    """

    # Letters (any script) and numbers; apostrophes inside words
    _TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\d+", re.UNICODE)

    def __init__(
        self,
        remove_stopwords: bool = True,
        stem: bool = False,
        stopwords: Optional[Set[str]] = None,
    ):
        self.remove_stopwords = remove_stopwords
        self.stem = stem
        self.stopwords = stopwords or DEFAULT_STOPWORDS
        self._stemmer = None
        if stem:
            try:
                from nltk.stem.porter import PorterStemmer
                self._stemmer = PorterStemmer()
            except ImportError:
                self.stem = False

    def analyze(self, text: str) -> List[str]:
        if not text:
            return []
        text = unicodedata.normalize("NFKC", text).lower()
        tokens = self._TOKEN_RE.findall(text)
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stopwords and len(t) > 1]
        if self.stem and self._stemmer is not None:
            tokens = [self._stemmer.stem(t) for t in tokens]
        return tokens


class IdentityAnalyzer(Analyzer):
    """Pass-through for testing."""

    def analyze(self, text: str) -> List[str]:
        return text.lower().split() if text else []
