"""From-scratch inverted index with optional delta + variable-byte compression."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

from src.analysis.analyzer import Analyzer, SimpleAnalyzer


@dataclass
class Posting:
    doc_id: int
    tf: int


@dataclass
class InvertedIndex:
    """In-memory inverted index.

    Structure:
      term → list[(doc_id, term_frequency)]
      plus doc_length[doc_id], avg_doc_length, df[term], N
    """

    postings: Dict[str, List[Posting]] = field(default_factory=lambda: defaultdict(list))
    doc_length: Dict[int, int] = field(default_factory=dict)
    df: Dict[str, int] = field(default_factory=dict)
    N: int = 0
    avg_doc_length: float = 0.0
    analyzer: Analyzer = field(default_factory=SimpleAnalyzer)
    documents: Dict[int, str] = field(default_factory=dict)
    # term -> doc_id -> sorted token positions (for phrase queries)
    positions: Dict[str, Dict[int, List[int]]] = field(default_factory=dict)
    store_positions: bool = True
    _finalized: bool = False

    def add_document(self, doc_id: int, text: str, replace: bool = True) -> None:
        """Index a document.

        If doc_id already exists:
          - replace=True (default): remove old postings and re-index
          - replace=False: raise ValueError
        """
        if doc_id in self.documents:
            if not replace:
                raise ValueError(f"doc_id {doc_id} already exists")
            self._remove_document(doc_id)

        tokens = self.analyzer.analyze(text)
        self.documents[doc_id] = text
        if not tokens:
            self.doc_length[doc_id] = 0
            self._finalized = False
            return

        tf: Dict[str, int] = defaultdict(int)
        for t in tokens:
            tf[t] += 1

        self.doc_length[doc_id] = len(tokens)
        for term, freq in tf.items():
            self.postings[term].append(Posting(doc_id=doc_id, tf=freq))
        if self.store_positions:
            for pos, term in enumerate(tokens):
                self.positions.setdefault(term, {}).setdefault(doc_id, []).append(pos)
        self._finalized = False

    def _remove_document(self, doc_id: int) -> None:
        """Remove all postings belonging to doc_id."""
        empty_terms = []
        for term, plist in self.postings.items():
            new_list = [p for p in plist if p.doc_id != doc_id]
            if new_list:
                self.postings[term] = new_list
            else:
                empty_terms.append(term)
        for term in empty_terms:
            del self.postings[term]
        self.doc_length.pop(doc_id, None)
        self.documents.pop(doc_id, None)
        for term in list(self.positions.keys()):
            self.positions[term].pop(doc_id, None)
            if not self.positions[term]:
                del self.positions[term]

    def finalize(self) -> None:
        """Compute df, N, avg_doc_length and sort postings by doc_id.

        Safe to call multiple times – df is recomputed from scratch.
        """
        self.N = len(self.doc_length)
        if self.N == 0:
            self.avg_doc_length = 0.0
            self.df = {}
            self._finalized = True
            return

        total_len = sum(self.doc_length.values())
        self.avg_doc_length = total_len / self.N

        # Always rebuild df to avoid stale values on repeated finalize()
        new_df: Dict[str, int] = {}
        for term, plist in self.postings.items():
            plist.sort(key=lambda p: p.doc_id)
            new_df[term] = len(plist)
        self.df = new_df
        self._finalized = True

    def get_postings(self, term: str) -> List[Posting]:
        return self.postings.get(term, [])

    def terms(self) -> Iterable[str]:
        return self.postings.keys()

    # ---------- Compression helpers (delta + variable-byte) ----------

    @staticmethod
    def _vbyte_encode(n: int) -> bytes:
        if n < 0:
            raise ValueError("vbyte expects non-negative")
        out = bytearray()
        while True:
            byte = n & 0x7F
            n >>= 7
            if n:
                out.append(byte)
            else:
                out.append(byte | 0x80)
                break
        return bytes(out)

    @staticmethod
    def _vbyte_decode(data: bytes, start: int = 0) -> Tuple[int, int]:
        n = 0
        shift = 0
        i = start
        while i < len(data):
            byte = data[i]
            i += 1
            n |= (byte & 0x7F) << shift
            if byte & 0x80:
                return n, i
            shift += 7
        raise ValueError("truncated vbyte sequence")

    def compress_postings(self, term: str) -> bytes:
        plist = self.get_postings(term)
        if not plist:
            return b""
        out = bytearray()
        prev = 0
        for p in plist:
            delta = p.doc_id - prev
            out.extend(self._vbyte_encode(delta))
            out.extend(self._vbyte_encode(p.tf))
            prev = p.doc_id
        return bytes(out)

    def decompress_postings(self, data: bytes) -> List[Posting]:
        if not data:
            return []
        result: List[Posting] = []
        prev = 0
        i = 0
        while i < len(data):
            delta, i = self._vbyte_decode(data, i)
            tf, i = self._vbyte_decode(data, i)
            doc_id = prev + delta
            result.append(Posting(doc_id=doc_id, tf=tf))
            prev = doc_id
        return result

    def index_size_bytes(self, compressed: bool = False) -> int:
        if not compressed:
            size = 0
            for term, plist in self.postings.items():
                size += len(term.encode("utf-8")) + 4
                size += len(plist) * 8
            return size
        size = 0
        for term in self.postings:
            size += len(term.encode("utf-8")) + 4
            size += len(self.compress_postings(term))
        return size
