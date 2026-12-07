# Hybrid Search Engine

![CI](https://github.com/HarshitJoshi-KGP/hybrid-search-engine/actions/workflows/ci.yml/badge.svg)

A search engine built from the ground up and evaluated honestly: a **from-scratch inverted index with BM25**, **FAISS dense retrieval**, **hybrid fusion (RRF and weighted)**, **cross-encoder reranking**, and **typo-tolerant autocomplete**, served through FastAPI with a query cache, Prometheus metrics, and a Streamlit comparison UI.

The point of the project is the evaluation: every component is measured against the others on a standard IR benchmark (BEIR SciFact) with nDCG@10, Recall@k, MRR@10, latency percentiles and index size.

## Architecture

```
Documents (BEIR / JSONL)
        |
        v
   Analyzer (Unicode-aware tokenizer, stopwords, optional Porter stemming)
        |
   +----+--------------------------+
   v                               v
Inverted index                Sentence-transformer
(postings, tf, positions,     embeddings (MiniLM)
 vbyte-compressed)                 |
   |                          FAISS index
 BM25 scorer                  (flat | HNSW | IVF | IVF-PQ,
   |                           inner product on unit vectors)
   +---------------+---------------+
                   v
        Fusion: RRF  or  weighted min-max
                   |
        Cross-encoder rerank (top-50 -> top-k)
                   |
   FastAPI  /search /boolean /suggest /index /explain /metrics
        |-- LRU query cache (cleared on /index)
        |-- Prometheus metrics
   Streamlit UI (side-by-side BM25 | dense | hybrid | hybrid+rerank)

Autocomplete: trie with cached top-k completions + SymSpell typo correction
```

## What is implemented from scratch

| Component | Details |
|---|---|
| Inverted index | postings with term frequency and positions, doc lengths, replace/delete semantics, delta + variable-byte compression with round-trip tests |
| BM25 | Okapi BM25 (k1, b configurable) with per-term score explanations (`/explain`) |
| Boolean / phrase queries | sorted-postings AND / OR / NOT, exact phrase matching via positional postings |
| Fusion | Reciprocal Rank Fusion; weighted fusion using the real BM25 and cosine scores (min-max normalised) |
| Autocomplete | trie with cached top-k completions per node, SymSpell delete-based typo tolerance |
| Evaluation | nDCG@k, Recall@k, MRR@k, parameter sweeps, ablations, error analysis, ANN-vs-exact overlap |

Dense retrieval (sentence-transformers + FAISS) and the cross-encoder are used as libraries.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q

# API on the small built-in demo corpus (downloads the embedding model on first run)
uvicorn src.api.main:app --reload
# BM25 only, no model download:
DISABLE_MODELS=1 uvicorn src.api.main:app --reload     # PowerShell: $env:DISABLE_MODELS="1"

# UI (second terminal)
streamlit run src/api/ui.py
```

Serve a real corpus: `SEARCH_DATASET=scifact` (needs `pip install -e ".[benchmark]"`) or
`SEARCH_CORPUS_JSONL=path/to/docs.jsonl` with one `{"id": "...", "text": "..."}` per line.

Docker: `docker compose -f docker/docker-compose.yml up --build`
(set `SEARCH_DATASET=scifact EXTRAS=benchmark` to serve SciFact).

## API

| Endpoint | Purpose |
|---|---|
| `GET /search?q=&mode=bm25\|dense\|hybrid\|hybrid_rerank&top_k=` | ranked results; response includes `effective_mode` if a component was unavailable |
| `GET /boolean?must=a,b&should=&must_not=&phrase=` | Boolean / phrase retrieval |
| `GET /suggest?prefix=` | autocomplete with typo tolerance |
| `POST /index` | add or replace a document (BM25, autocomplete and cache update immediately; new ids are added to the dense index) |
| `GET /explain?q=&doc_id=` | per-term BM25 contributions |
| `GET /health`, `GET /metrics` | health and Prometheus metrics |

Known limitation: replacing an existing document id updates BM25 but cannot remove its old FAISS vector (flat/HNSW do not support deletion), so `dense_updated` is `false` in that case.

## Evaluation

```bash
pip install -e ".[benchmark]"
python -m src.eval.run_benchmark --dataset scifact --rerank --index-types flat,hnsw,ivfpq
```

This writes `benchmark_results.md` containing the main results table, index size and build time, ANN overlap vs the exact index, the k1/b grid, stemming/stopword ablation, RRF-k and alpha sweeps, and error analysis.

### Results on BEIR SciFact

| System | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 ms | p95 ms | Index bytes |
|---|---|---|---|---|---|---|---|
| BM25 (this repo) | - | - | - | - | - | - | - |
| BM25 (rank_bm25 library) | - | - | - | - | - | - | - |
| Dense (flat) | - | - | - | - | - | - | - |
| Dense (HNSW) | - | - | - | - | - | - | - |
| Hybrid (RRF) | - | - | - | - | - | - | - |
| Hybrid (weighted) | - | - | - | - | - | - | - |
| Hybrid RRF + cross-encoder | - | - | - | - | - | - | - |

> Fill this table from `benchmark_results.md` after your SciFact run, then delete this note.

### Findings

> Write 3-5 sentences from your own results: where BM25 beats dense and why, what hybrid adds, what the reranker costs in latency, and how much accuracy HNSW/IVF-PQ gives up for speed.

## Repository layout

```
src/
  analysis/   tokenizer / analyzer
  index/      inverted index, compression, boolean + phrase queries
  ranking/    bm25, fusion, cross-encoder reranker
  dense/      embedding model + FAISS wrapper
  suggest/    trie, SymSpell
  api/        FastAPI app, LRU cache, Streamlit UI
  eval/       metrics, dataset loaders, benchmark runner, sweeps
tests/        unit + API tests (no model downloads needed)
docker/       Dockerfile, docker-compose.yml
```

## Design notes and trade-offs

- **RRF vs weighted fusion:** RRF needs no score normalisation and is robust; weighted fusion can win when score scales are well behaved and alpha is tuned.
- **Why rerank only a small pool:** cross-encoders are expensive per (query, document) pair, so they only see the fused top candidates.
- **ANN indexes:** HNSW gives high recall at higher memory; IVF-PQ shrinks the index at some recall cost. The benchmark reports overlap@10 against the exact index so the trade-off is measured, not assumed.
- **Scaling beyond one process:** shard the index by document id, replicate for read throughput, merge segments periodically (as Lucene does), and move the cache to Redis.
- **Tuning caution:** the k1/b and alpha sweeps are reported for sensitivity; defaults are kept at standard values rather than tuned on the test queries.
