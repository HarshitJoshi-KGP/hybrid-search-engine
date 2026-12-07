"""Prefix trie for autocomplete with frequency-weighted top-k completions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class TrieNode:
    children: Dict[str, "TrieNode"] = field(default_factory=dict)
    is_end: bool = False
    frequency: int = 0
    top_completions: List[Tuple[str, int]] = field(default_factory=list)


class Trie:
    def __init__(self, max_completions: int = 8):
        self.root = TrieNode()
        self.max_completions = max_completions
        self._caches_built = False

    def insert(self, word: str, frequency: int = 1) -> None:
        """Insert or update. Frequencies are summed on repeat inserts."""
        node = self.root
        for ch in word:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_end = True
        node.frequency += frequency  # sum, not max
        # Invalidate caches – rebuild lazily on next suggest() after build_caches()
        self._caches_built = False
        self._invalidate_path(word)

    def _invalidate_path(self, word: str) -> None:
        """Clear cached completions along the path so they are recomputed."""
        node = self.root
        node.top_completions = []
        for ch in word:
            if ch not in node.children:
                return
            node = node.children[ch]
            node.top_completions = []

    def _collect(self, node: TrieNode, prefix: str, results: List[Tuple[str, int]]) -> None:
        if node.is_end:
            results.append((prefix, node.frequency))
        for ch, child in node.children.items():
            self._collect(child, prefix + ch, results)

    def build_caches(self) -> None:
        """Compute top-k completions bottom-up."""

        def dfs(node: TrieNode, prefix: str) -> List[Tuple[str, int]]:
            results: List[Tuple[str, int]] = []
            if node.is_end:
                results.append((prefix, node.frequency))
            for ch, child in sorted(node.children.items()):
                results.extend(dfs(child, prefix + ch))
            results.sort(key=lambda x: (-x[1], x[0]))
            node.top_completions = results[: self.max_completions]
            return results

        dfs(self.root, "")
        self._caches_built = True

    def suggest(self, prefix: str, limit: Optional[int] = None) -> List[Tuple[str, int]]:
        limit = limit or self.max_completions
        node = self.root
        for ch in prefix:
            if ch not in node.children:
                return []
            node = node.children[ch]

        if self._caches_built and node.top_completions:
            return node.top_completions[:limit]

        # Live collect (and optionally rebuild caches)
        results: List[Tuple[str, int]] = []
        self._collect(node, prefix, results)
        results.sort(key=lambda x: (-x[1], x[0]))
        return results[:limit]
