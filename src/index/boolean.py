"""Boolean (AND/OR/NOT) and phrase queries over postings lists."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from src.index.inverted_index import InvertedIndex, Posting


def _doc_ids(postings: Sequence[Posting]) -> List[int]:
    return [p.doc_id for p in postings]


def intersect(a: Sequence[int], b: Sequence[int]) -> List[int]:
    """Sorted postings intersection (AND)."""
    out: List[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def union(a: Sequence[int], b: Sequence[int]) -> List[int]:
    """Sorted postings union (OR)."""
    out: List[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    if i < len(a):
        out.extend(a[i:])
    if j < len(b):
        out.extend(b[j:])
    return out


def difference(a: Sequence[int], b: Sequence[int]) -> List[int]:
    """Sorted postings difference (AND NOT)."""
    out: List[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        elif a[i] < b[j]:
            out.append(a[i])
            i += 1
        else:
            j += 1
    if i < len(a):
        out.extend(a[i:])
    return out


def boolean_query(
    index: InvertedIndex,
    must: Sequence[str] = (),
    should: Sequence[str] = (),
    must_not: Sequence[str] = (),
) -> List[int]:
    """
    Evaluate a simple Boolean query.
    - must: AND of terms
    - should: OR of terms (if must is empty, should alone is the candidate set)
    - must_not: exclude docs containing any of these terms
    """
    candidates: Optional[List[int]] = None

    for term in must:
        ids = _doc_ids(index.get_postings(term))
        candidates = ids if candidates is None else intersect(candidates, ids)
        if candidates is not None and not candidates:
            return []

    if should:
        should_ids: List[int] = []
        for term in should:
            should_ids = union(should_ids, _doc_ids(index.get_postings(term)))
        if candidates is None:
            candidates = should_ids
        else:
            candidates = intersect(candidates, should_ids)

    if candidates is None:
        return []

    for term in must_not:
        candidates = difference(candidates, _doc_ids(index.get_postings(term)))
    return candidates


def phrase_query(
    index: InvertedIndex,
    terms: Sequence[str],
    positions: Optional[Dict[str, Dict[int, List[int]]]] = None,
) -> List[int]:
    """
    Exact phrase query using positional postings.
    `positions` maps term -> doc_id -> sorted list of token positions.
    If the index has no positions, returns empty.
    """
    if not terms:
        return []
    if positions is None:
        positions = getattr(index, "positions", None)
    if not positions:
        return []

    # Start with docs containing the first term
    first = terms[0]
    if first not in positions:
        return []
    candidates = set(positions[first].keys())
    for term in terms[1:]:
        if term not in positions:
            return []
        candidates &= set(positions[term].keys())
    if not candidates:
        return []

    hits: List[int] = []
    for doc_id in sorted(candidates):
        pos_lists = [positions[t].get(doc_id, []) for t in terms]
        # Walk first term positions and check offsets
        for p0 in pos_lists[0]:
            ok = True
            for offset, plist in enumerate(pos_lists[1:], start=1):
                # binary-ish linear scan is fine for small lists
                if (p0 + offset) not in set(plist):
                    ok = False
                    break
            if ok:
                hits.append(doc_id)
                break
    return hits
