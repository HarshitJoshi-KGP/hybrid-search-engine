"""FastAPI serving layer wired to the real hybrid-search components.

Environment variables
---------------------
SEARCH_DATASET       toy (default demo corpus) | scifact | nfcorpus  (needs `beir`)
SEARCH_CORPUS_JSONL  path to a JSONL file with {"id": ..., "text": ...} per line
DISABLE_MODELS       1 -> skip loading the embedding model and cross-encoder (BM25 only)
ENABLE_RERANKER      1 (default) | 0 -> load the cross-encoder for mode=hybrid_rerank
DENSE_INDEX_TYPE     flat (default) | hnsw | ivf | ivfpq
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.analysis.analyzer import SimpleAnalyzer
from src.api.cache import LRUCache
from src.index.boolean import boolean_query, phrase_query
from src.index.inverted_index import InvertedIndex
from src.ranking.bm25 import BM25
from src.ranking.fusion import reciprocal_rank_fusion
from src.suggest.symspell import SymSpell
from src.suggest.trie import Trie

logger = logging.getLogger("hybrid_search")

# ---- global state (populated at startup) ---------------------------------
_dense = None
_reranker = None
_index: InvertedIndex | None = None
_bm25: BM25 | None = None
_trie: Trie | None = None
_symspell: SymSpell | None = None
_ext_ids: dict[int, str] = {}  # internal int id -> external id (e.g. BEIR doc id)
_cache = LRUCache(capacity=2048)

# ---- Prometheus (optional) -----------------------------------------------
try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

    SEARCH_COUNT = Counter("search_requests_total", "Search requests", ["mode"])
    SEARCH_LATENCY = Histogram("search_latency_seconds", "Search latency", ["mode"])
    CACHE_HITS = Counter("search_cache_hits_total", "Query cache hits")
    CACHE_MISSES = Counter("search_cache_misses_total", "Query cache misses")
    _HAS_PROM = True
except ImportError:  # pragma: no cover
    _HAS_PROM = False


DEMO_DOCS = {
    0: "Machine learning algorithms for information retrieval and ranking",
    1: "Deep neural networks and dense vector embeddings for semantic search",
    2: "BM25 is a probabilistic ranking function used in search engines",
    3: "Hybrid search combines lexical BM25 with dense retrieval methods",
    4: "FAISS enables efficient approximate nearest neighbor search at scale",
    5: "Cross-encoder models rerank candidate documents for higher precision",
    6: "Agriculture crop yield prediction using satellite imagery and ML",
    7: "Food science research on protein structures and nutrition abstracts",
}


def _load_corpus() -> dict[int, tuple[str, str]]:
    """Return {internal_id: (external_id, text)} from env configuration."""
    jsonl = os.getenv("SEARCH_CORPUS_JSONL")
    if jsonl:
        out: dict[int, tuple[str, str]] = {}
        with open(jsonl, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                row = json.loads(line)
                out[i] = (str(row.get("id", i)), str(row["text"]))
        return out
    name = os.getenv("SEARCH_DATASET", "toy").lower()
    if name in ("scifact", "nfcorpus"):
        from src.eval.datasets import load_dataset

        ds = load_dataset(name)
        return {i: (did, text) for i, (did, text) in enumerate(ds.corpus.items())}
    return {i: (str(i), t) for i, t in DEMO_DOCS.items()}


def _build_state() -> None:
    global _index, _bm25, _trie, _symspell, _dense, _reranker
    _ext_ids.clear()
    corpus = _load_corpus()
    analyzer = SimpleAnalyzer(remove_stopwords=True, stem=False)
    idx = InvertedIndex(analyzer=analyzer)
    for doc_id, (ext, text) in corpus.items():
        _ext_ids[doc_id] = ext
        idx.add_document(doc_id, text)
    idx.finalize()
    _index, _bm25 = idx, BM25(idx)

    _trie = Trie()
    _symspell = SymSpell(max_distance=2)
    for term, plist in idx.postings.items():
        _trie.insert(term, frequency=len(plist))
        _symspell.add(term, frequency=len(plist))
    _trie.build_caches()

    _dense = _reranker = None
    if os.getenv("DISABLE_MODELS", "0") == "1":
        logger.info("DISABLE_MODELS=1 -> BM25-only mode")
        return
    try:
        from src.dense.embedder import DenseRetriever

        _dense = DenseRetriever(index_type=os.getenv("DENSE_INDEX_TYPE", "flat"))
        ids = list(corpus.keys())
        _dense.index_documents(ids, [corpus[i][1] for i in ids])
    except Exception as e:  # noqa: BLE001
        logger.warning("Dense retriever unavailable: %s", e)
        _dense = None
    if os.getenv("ENABLE_RERANKER", "1") == "1":
        try:
            from src.ranking.reranker import CrossEncoderReranker

            _reranker = CrossEncoderReranker()
        except Exception as e:  # noqa: BLE001
            logger.warning("Reranker unavailable: %s", e)
            _reranker = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    _cache.clear()
    _build_state()
    yield


app = FastAPI(
    title="Hybrid Search Engine",
    description="From-scratch BM25 + FAISS dense + RRF hybrid + cross-encoder rerank + autocomplete",
    version="0.3.0",
    lifespan=lifespan,
)


# ---- schemas --------------------------------------------------------------
class SearchResult(BaseModel):
    doc_id: int
    external_id: str | None = None
    score: float
    snippet: str | None = None


class SearchResponse(BaseModel):
    query: str
    mode: str
    effective_mode: str
    results: list[SearchResult]
    latency_ms: float
    cache_hit: bool = False


class SuggestResponse(BaseModel):
    prefix: str
    suggestions: list[str]


class IndexRequest(BaseModel):
    doc_id: int
    text: str = Field(..., min_length=1)
    external_id: str | None = None


# ---- endpoints ------------------------------------------------------------
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "docs": _index.N if _index else 0,
        "dense": _dense is not None,
        "reranker": _reranker is not None,
    }


def _ranked_to_results(ranked: list[tuple[int, float]], top_k: int) -> list[SearchResult]:
    out = []
    for doc_id, score in ranked[:top_k]:
        snippet = (_index.documents.get(doc_id, "") if _index else "")[:200]
        out.append(
            SearchResult(
                doc_id=doc_id, external_id=_ext_ids.get(doc_id), score=float(score), snippet=snippet
            )
        )
    return out


@app.get("/search", response_model=SearchResponse)
async def search(
    q: str = Query(..., min_length=1),
    mode: str = Query("hybrid", pattern="^(bm25|dense|hybrid|hybrid_rerank)$"),
    top_k: int = Query(10, ge=1, le=100),
):
    if _bm25 is None or _index is None:
        raise HTTPException(503, "Index not ready")
    if mode == "dense" and _dense is None:
        raise HTTPException(503, "Dense retriever not available")

    cache_key = f"{mode}:{top_k}:{q}"
    cached = _cache.get(cache_key)
    if cached is not None:
        if _HAS_PROM:
            CACHE_HITS.inc()
            SEARCH_COUNT.labels(mode=mode).inc()
        return cached
    if _HAS_PROM:
        CACHE_MISSES.inc()

    start = time.perf_counter()
    effective = mode
    pool = max(top_k, 50)
    if mode == "bm25":
        ranked = _bm25.search(q, top_k=top_k)
    elif mode == "dense":
        ranked = _dense.search(q, top_k=top_k)
    else:
        bm25_ranked = _bm25.search(q, top_k=pool)
        if _dense is not None:
            dense_ranked = _dense.search(q, top_k=pool)
            ranked = reciprocal_rank_fusion([bm25_ranked, dense_ranked], top_k=pool)
        else:
            ranked, effective = bm25_ranked, "bm25"  # degrade explicitly, never silently
        if mode == "hybrid_rerank":
            if _reranker is not None:
                cands = [(d, _index.documents.get(d, "")) for d, _ in ranked[:pool]]
                ranked = _reranker.rerank(q, cands, top_k=top_k)
            else:
                effective = effective + "(no reranker)"

    latency = (time.perf_counter() - start) * 1000
    if _HAS_PROM:
        SEARCH_COUNT.labels(mode=mode).inc()
        SEARCH_LATENCY.labels(mode=mode).observe(latency / 1000.0)

    resp = SearchResponse(
        query=q,
        mode=mode,
        effective_mode=effective,
        results=_ranked_to_results(ranked, top_k),
        latency_ms=latency,
    )
    _cache.set(cache_key, resp.model_copy(update={"cache_hit": True}))
    return resp


@app.get("/boolean")
async def boolean(
    must: str = Query("", description="comma-separated terms (AND)"),
    should: str = Query("", description="comma-separated terms (OR)"),
    must_not: str = Query("", description="comma-separated terms (NOT)"),
    phrase: str = Query("", description="exact phrase, e.g. 'machine learning'"),
    limit: int = Query(20, ge=1, le=200),
):
    """Boolean / phrase retrieval over the inverted index (unranked, by doc id)."""
    if _index is None:
        raise HTTPException(503, "Index not ready")
    an = _index.analyzer

    def toks(s: str) -> list[str]:
        out: list[str] = []
        for part in s.split(","):
            out.extend(an.analyze(part))
        return out

    if phrase:
        ids = phrase_query(_index, an.analyze(phrase))
    else:
        ids = boolean_query(_index, must=toks(must), should=toks(should), must_not=toks(must_not))
    return {
        "count": len(ids),
        "results": [
            {"doc_id": d, "external_id": _ext_ids.get(d), "snippet": _index.documents.get(d, "")[:200]}
            for d in ids[:limit]
        ],
    }


@app.get("/suggest", response_model=SuggestResponse)
async def suggest(prefix: str = Query(..., min_length=1), limit: int = Query(8, ge=1, le=20)):
    if _trie is None:
        return SuggestResponse(prefix=prefix, suggestions=[])
    prefix = prefix.lower()
    suggestions = [term for term, _ in _trie.suggest(prefix, limit=limit)]
    if len(suggestions) < limit and _symspell is not None:
        tokens = prefix.split()
        last = tokens[-1] if tokens else prefix
        for term, _freq, _dist in _symspell.lookup(last, limit=limit):
            if term not in suggestions:
                suggestions.append(term)
            if len(suggestions) >= limit:
                break
    return SuggestResponse(prefix=prefix, suggestions=suggestions[:limit])


@app.post("/index")
async def index_document(req: IndexRequest):
    """Add or replace a document.

    BM25, autocomplete and typo-correction update immediately. New doc ids are also
    added to the dense index. Replacing an existing id updates BM25 only (FAISS flat/HNSW
    indexes cannot delete), so `dense_updated` is false in that case.
    """
    if _index is None or _bm25 is None:
        raise HTTPException(503, "Index not ready")
    existed = req.doc_id in _index.documents
    _index.add_document(req.doc_id, req.text, replace=True)
    _index.finalize()
    _ext_ids[req.doc_id] = req.external_id or str(req.doc_id)
    for term in _index.analyzer.analyze(req.text):
        df = len(_index.postings.get(term, []))
        if _trie is not None:
            _trie.insert(term, frequency=1)
        if _symspell is not None:
            _symspell.add(term, frequency=df)
    if _trie is not None:
        _trie.build_caches()

    dense_updated = False
    if _dense is not None and not existed:
        try:
            _dense.add_documents([req.doc_id], [req.text])
            dense_updated = True
        except Exception as e:  # noqa: BLE001
            logger.warning("Dense add failed: %s", e)
    _cache.clear()  # cached results are now stale
    return {
        "status": "replaced" if existed else "indexed",
        "doc_id": req.doc_id,
        "N": _index.N,
        "dense_updated": dense_updated,
    }


@app.get("/explain")
async def explain(q: str, doc_id: int):
    if _bm25 is None or _index is None:
        raise HTTPException(503, "Index not ready")
    if doc_id not in _index.documents:
        raise HTTPException(404, f"doc_id {doc_id} not found")
    contrib = _bm25.explain(q, doc_id)
    return {
        "query": q,
        "doc_id": doc_id,
        "contributions": contrib,
        "total": sum(contrib.values()),
        "snippet": _index.documents.get(doc_id, "")[:300],
    }


@app.get("/metrics")
async def metrics():
    if _HAS_PROM:
        from starlette.responses import Response

        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
    return {  # pragma: no cover
        "cache_hit_rate": _cache.hit_rate,
        "cache_hits": _cache.hits,
        "cache_misses": _cache.misses,
        "docs": _index.N if _index else 0,
    }
