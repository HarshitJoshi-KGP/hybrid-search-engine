# Benchmark report: scifact

Corpus: 5,183 documents, 300 queries (queries with relevance judgments: 300).
Run: `python -m src.eval.run_benchmark --dataset scifact --rerank --index-types flat,hnsw,ivfpq` (CPU only).

## Main results

| System | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 ms | p95 ms | p99 ms | Index bytes |
|---|---|---|---|---|---|---|---|---|
| BM25 (this repo) | 0.6792 | 0.7941 | 0.8892 | 0.6484 | 1.7 | 4.3 | 5.5 | 1,515,588 |
| BM25 (rank_bm25 library) | 0.6809 | 0.7964 | 0.8859 | 0.6498 | 12.3 | 24.1 | 27.4 | - |
| Dense (flat) | 0.6451 | 0.7833 | 0.9250 | 0.6047 | 9.2 | 11.6 | 12.6 | 7,961,133 |
| Dense (hnsw) | 0.6451 | 0.7833 | 0.9267 | 0.6047 | 8.7 | 10.8 | 12.3 | 9,368,406 |
| Dense (ivfpq) | 0.5007 | 0.6324 | 0.8160 | 0.4696 | 8.2 | 10.7 | 12.2 | 672,188 |
| Hybrid (RRF, k=60) | 0.6997 | 0.8162 | 0.9510 | 0.6691 | 11.0 | 14.8 | 16.2 | - |
| Hybrid (weighted, alpha=0.5) | 0.7176 | 0.8343 | 0.9517 | 0.6855 | 11.0 | 14.8 | 16.2 | - |
| Hybrid RRF + cross-encoder (top 50) | 0.6918 | 0.8206 | 0.9353 | 0.6602 | 2268.0 | 2674.0 | 2863.4 | - |

Latencies are per-query retrieval times on this machine (dense includes query encoding; hybrid = BM25 + dense; rerank row adds cross-encoder time). Index bytes for BM25 is the vbyte-compressed postings size.

## Index size and build

- BM25 postings: raw 4,413,637 B, compressed 1,515,588 B (ratio 34.34%), build time 1.94 s

## Dense index comparison (ANN accuracy vs the exact flat index)

| Index | Build s | Bytes | Overlap@10 vs flat |
|---|---|---|---|
| flat | 121.7 | 7961133 | 1.000 (exact) |
| hnsw | 123.1 | 9368406 | 0.996 |
| ivfpq | 131.2 | 672188 | 0.507 |

## BM25 k1 / b grid

| k1 | b | nDCG@10 | MRR@10 |
|---|---|---|---|
| 0.9 | 0.4 | 0.6695 | 0.6392 |
| 0.9 | 0.75 | 0.6729 | 0.6425 |
| 0.9 | 1.0 | 0.6795 | 0.6508 |
| 1.2 | 0.4 | 0.6703 | 0.6415 |
| 1.2 | 0.75 | 0.6792 | 0.6484 |
| 1.2 | 1.0 | 0.6788 | 0.6463 |
| 1.5 | 0.4 | 0.6702 | 0.6409 |
| 1.5 | 0.75 | 0.6799 | 0.6493 |
| 1.5 | 1.0 | 0.6756 | 0.6415 |
| 2.0 | 0.4 | 0.6729 | 0.6444 |
| 2.0 | 0.75 | 0.6728 | 0.6425 |
| 2.0 | 1.0 | 0.6718 | 0.6382 |

## Stemming / stopword ablation

| stem | stopwords | nDCG@10 |
|---|---|---|
| False | True | 0.6792 |
| False | False | 0.6752 |
| True | True | 0.6987 |
| True | False | 0.6983 |

## RRF k sweep

| k | nDCG@10 |
|---|---|
| 10 | 0.7183 |
| 30 | 0.7066 |
| 60 | 0.6997 |
| 100 | 0.6974 |

## Weighted fusion alpha sweep (alpha = BM25 weight)

| alpha | nDCG@10 |
|---|---|
| 0.00 | 0.6451 |
| 0.25 | 0.6928 |
| 0.50 | 0.7176 |
| 0.75 | 0.7125 |
| 1.00 | 0.6792 |

## Error analysis

### Queries where BM25 beats dense

- `70` 'Activation of PPM1D suppresses p53 function.': BM25 MRR 1.00 vs dense 0.00
- `198` 'CCL19 is absent within dLNs.': BM25 MRR 1.00 vs dense 0.00
- `294` 'Crossover hot spots are not found within gene promoters in Saccharomyces cerevisiae.': BM25 MRR 1.00 vs dense 0.00
- `587` 'In transgenic mice harboring green florescent protein under the control of the Sox2 promoter, less than ten percent of the cells with green florescent colocalize with cell proliferation markers.': BM25 MRR 1.00 vs dense 0.00
- `660` 'Ivermectin is used to treat onchocerciasis.': BM25 MRR 1.00 vs dense 0.00

### Queries where dense beats BM25

- `514` 'High dietary calcium intakes are unnecessary for prevention of secondary hyperparathyroidism in subjects with 25(OH)D levels above 75 nmol/liter.': dense MRR 1.00 vs BM25 0.00
- `1241` 'The myocardial lineage develops from cardiac progenitors of mesodermal origin.': dense MRR 1.00 vs BM25 0.00
- `1278` 'The treatment of cancer patients with co-IR blockade does not cause any adverse autoimmune events.': dense MRR 1.00 vs BM25 0.00
- `1279` 'The treatment of cancer patients with co-IR blockade precipitates adverse autoimmune events.': dense MRR 1.00 vs BM25 0.00
- `1382` 'aPKCz causes tumour enhancement by affecting glutamine metabolism.': dense MRR 1.00 vs BM25 0.00
