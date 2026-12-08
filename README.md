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

This writes `benchmark_results.md` (the full report from the run below is committed as [`docs/benchmark_scifact.md`](docs/benchmark_scifact.md)) containing the main results table, index size and build time, ANN overlap vs the exact index, the k1/b grid, stemming/stopword ablation, RRF-k and alpha sweeps, and error analysis.

### Results on BEIR SciFact

5,183 documents, 300 queries, CPU only. Latency is per query (dense includes query encoding).

| System | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 ms | p95 ms | Index size |
|---|---|---|---|---|---|---|---|
| BM25 (this repo) | 0.6792 | 0.7941 | 0.8892 | 0.6484 | 1.7 | 4.3 | 1.5 MB (compressed) |
| BM25 (`rank_bm25` library) | 0.6809 | 0.7964 | 0.8859 | 0.6498 | 12.3 | 24.1 | - |
| Dense, flat (MiniLM-L6) | 0.6451 | 0.7833 | 0.9250 | 0.6047 | 9.2 | 11.6 | 8.0 MB |
| Dense, HNSW | 0.6451 | 0.7833 | 0.9267 | 0.6047 | 8.7 | 10.8 | 9.4 MB |
| Dense, IVF-PQ | 0.5007 | 0.6324 | 0.8160 | 0.4696 | 8.2 | 10.7 | 0.67 MB |
| Hybrid, RRF (k=60) | 0.6997 | 0.8162 | 0.9510 | 0.6691 | 11.0 | 14.8 | - |
| **Hybrid, weighted (alpha=0.5)** | **0.7176** | **0.8343** | **0.9517** | **0.6855** | 11.0 | 14.8 | - |
| Hybrid RRF + cross-encoder (top 50) | 0.6918 | 0.8206 | 0.9353 | 0.6602 | 2268 | 2674 | - |

Supporting measurements:

| Measurement | Result |
|---|---|
| BM25 postings, vbyte + delta compressed | 1.52 MB vs 4.41 MB raw (34%), built in 1.9 s |
| HNSW overlap@10 with the exact index | 0.996 |
| IVF-PQ overlap@10 with the exact index | 0.507 (12x smaller than flat) |
| Stemming (Porter), BM25 nDCG@10 | 0.6792 to 0.6987 |
| BM25 k1 / b grid (12 settings) | nDCG@10 between 0.6695 and 0.6799; defaults (1.2, 0.75) are within 0.001 of the best |
| RRF k sweep (10, 30, 60, 100) | 0.7183, 0.7066, 0.6997, 0.6974 |
| Weighted fusion alpha sweep (0, 0.25, 0.5, 0.75, 1) | 0.6451, 0.6928, 0.7176, 0.7125, 0.6792 |

The sweeps and ablations were run on the test queries and are reported as sensitivity analysis. Defaults (k1=1.2, b=0.75, RRF k=60, alpha=0.5) were fixed in advance and not tuned on them.

### Findings

- **The from-scratch BM25 is correct and faster.** It matches the `rank_bm25` library to within 0.002 nDCG@10 while answering queries about 7x faster (1.7 ms vs 12.3 ms p50), because it only touches the postings of the query terms instead of scoring every document.
- **Lexical and dense retrieval fail on different queries, so hybrid wins.** Dense has the better Recall@100 (0.925 vs 0.889) but lower nDCG@10 than BM25. Fusing them gives 0.7176 nDCG@10 with weighted fusion, +3.8 points over BM25 and +7.3 over dense, and the best recall at every cutoff. Weighted fusion beat RRF here (0.7176 vs 0.6997 at default settings).
- **The cross-encoder reranker did not help on this dataset.** It scored 0.6918 nDCG@10 (below both hybrid variants), nudged Recall@10 up slightly (0.8162 to 0.8206), and cost about 2.3 s per query on CPU, roughly 200x the hybrid retrieval latency. A likely reason is a domain mismatch: the model is trained on MS MARCO web queries while SciFact queries are scientific claims matched to abstracts. This was not tested further, so treat it as a hypothesis, and the result may differ on other corpora.
- **ANN trade-offs at this scale.** HNSW returned the same top-10 as exact search 99.6% of the time (identical nDCG) but gave no latency or size advantage on 5k documents, where query encoding dominates. IVF-PQ shrank the index 12x but halved top-10 agreement with the exact index (0.507). FAISS warned that the 5,183 vectors are fewer than the recommended number for 256 centroids, so IVF-PQ is undertrained here and its numbers are a pessimistic estimate; it would behave better on a larger corpus.
- **Preprocessing matters as much as the model.** Porter stemming alone lifted BM25 nDCG@10 by 2 points (0.6792 to 0.6987), while k1/b tuning moved it by less than 1 point. Stemming is available as an option but is off in the benchmark and API defaults.
- **Compression works.** Delta plus variable-byte encoding cut the postings to 34% of the raw size on real data.

### Error analysis (examples)

BM25 wins on queries built around rare exact tokens, such as gene and drug names, where the right abstract repeats the term verbatim:

| Query | BM25 MRR | Dense MRR |
|---|---|---|
| Activation of PPM1D suppresses p53 function. | 1.00 | 0.00 |
| CCL19 is absent within dLNs. | 1.00 | 0.00 |
| Ivermectin is used to treat onchocerciasis. | 1.00 | 0.00 |

Dense wins when the relevant abstract uses different wording from the claim, so word overlap is low:

| Query | BM25 MRR | Dense MRR |
|---|---|---|
| The myocardial lineage develops from cardiac progenitors of mesodermal origin. | 0.00 | 1.00 |
| High dietary calcium intakes are unnecessary for prevention of secondary hyperparathyroidism in subjects with 25(OH)D levels above 75 nmol/liter. | 0.00 | 1.00 |
| aPKCz causes tumour enhancement by affecting glutamine metabolism. | 0.00 | 1.00 |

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
