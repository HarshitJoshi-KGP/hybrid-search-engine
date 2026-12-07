"""End-to-end evaluation harness.

Usage:
  python -m src.eval.run_benchmark --dataset toy --skip-dense       # fast smoke test
  python -m src.eval.run_benchmark --dataset scifact --rerank       # full real run
  python -m src.eval.run_benchmark --dataset scifact --index-types flat,hnsw,ivfpq

Writes a complete Markdown report (results table, sweeps, ablations, error analysis)
to --output (default: benchmark_results.md). Paste the relevant tables into the README.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Sequence

from src.analysis.analyzer import SimpleAnalyzer
from src.eval.datasets import load_dataset
from src.eval.metrics import aggregate_metrics
from src.eval.sweeps import (
    ablation_stem_stop,
    error_analysis,
    grid_k1_b,
    sweep_alpha,
    sweep_rrf_k,
)
from src.index.inverted_index import InvertedIndex
from src.ranking.bm25 import BM25
from src.ranking.fusion import reciprocal_rank_fusion, weighted_fusion


def _percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def build_bm25(corpus: dict[str, str], stem: bool = False, stopwords: bool = True):
    analyzer = SimpleAnalyzer(remove_stopwords=stopwords, stem=stem)
    idx = InvertedIndex(analyzer=analyzer)
    id_map: dict[int, str] = {}
    rev: dict[str, int] = {}
    for i, (did, text) in enumerate(corpus.items()):
        id_map[i] = did
        rev[did] = i
        idx.add_document(i, text)
    idx.finalize()
    return BM25(idx), idx, id_map, rev


def run_bm25(bm25: BM25, id_map, queries, top_k=100):
    results, scored, latencies = {}, {}, []
    for qid, qtext in queries.items():
        t0 = time.perf_counter()
        ranked = bm25.search(qtext, top_k=top_k)
        latencies.append((time.perf_counter() - t0) * 1000)
        results[qid] = [id_map[d] for d, _ in ranked]
        scored[qid] = [(id_map[d], float(s)) for d, s in ranked]
    return results, scored, latencies


def run_dense(corpus, queries, index_type="flat", top_k=100):
    """Returns (results, scored, latencies, info). info has build time and index size."""
    empty = ({}, {}, [], {})
    try:
        from src.dense.embedder import DenseRetriever
    except ImportError as e:
        print(f"  dense skipped: {e}")
        return empty

    ids_str = list(corpus.keys())
    int_ids = list(range(len(ids_str)))
    rev = dict(zip(int_ids, ids_str, strict=True))
    try:
        t0 = time.perf_counter()
        retriever = DenseRetriever(index_type=index_type)
        retriever.index_documents(int_ids, list(corpus.values()))
        build_s = time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001
        print(f"  dense ({index_type}) failed: {e}")
        return empty

    info = {"build_s": build_s, "size": None}
    try:
        import faiss

        info["size"] = len(faiss.serialize_index(retriever.index))
    except Exception:  # noqa: BLE001
        pass

    results, scored, latencies = {}, {}, []
    for qid, qtext in queries.items():
        t0 = time.perf_counter()
        ranked = retriever.search(qtext, top_k=top_k)
        latencies.append((time.perf_counter() - t0) * 1000)
        results[qid] = [rev[d] for d, _ in ranked]
        scored[qid] = [(rev[d], float(s)) for d, s in ranked]
    return results, scored, latencies, info


def run_hybrid(bm25_scored, dense_scored, method="rrf", alpha=0.5, top_k=100):
    """Fuse ranked lists that carry real scores (RRF uses ranks; weighted uses the scores)."""
    results = {}
    for qid in bm25_scored:
        b = list(bm25_scored.get(qid, []))
        d = list(dense_scored.get(qid, []))
        if method == "rrf":
            fused = reciprocal_rank_fusion([b, d], top_k=top_k)
        else:
            fused = weighted_fusion(b, d, alpha=alpha, top_k=top_k)
        results[qid] = [doc for doc, _ in fused]
    return results


def run_rerank(fused_results, corpus, queries, pool=50, top_k=100):
    """Cross-encoder rerank of the top-`pool` fused candidates. Returns (results, per-query ms)."""
    from src.ranking.reranker import CrossEncoderReranker

    reranker = CrossEncoderReranker()
    out, lat = {}, []
    for qid, qtext in queries.items():
        cands = [(i, corpus[d]) for i, d in enumerate(fused_results.get(qid, [])[:pool])]
        names = fused_results.get(qid, [])[:pool]
        t0 = time.perf_counter()
        ranked = reranker.rerank(qtext, cands, top_k=top_k)
        lat.append((time.perf_counter() - t0) * 1000)
        out[qid] = [names[i] for i, _ in ranked]
    return out, lat


def ann_overlap(exact: dict, approx: dict, k: int = 10) -> float:
    """Mean overlap@k between an approximate index and the exact (flat) index."""
    vals = []
    for qid, ex in exact.items():
        a = set(approx.get(qid, [])[:k])
        e = set(ex[:k])
        if e:
            vals.append(len(a & e) / len(e))
    return statistics.mean(vals) if vals else 0.0


def fmt_row(name, metrics, latencies, index_size=None):
    p50 = _percentile(latencies, 50) if latencies else 0
    p95 = _percentile(latencies, 95) if latencies else 0
    p99 = _percentile(latencies, 99) if latencies else 0
    size = f"{index_size:,}" if index_size is not None else "-"
    return (
        f"| {name} | {metrics.get('ndcg@10', 0):.4f} | {metrics.get('recall@10', 0):.4f} "
        f"| {metrics.get('recall@100', 0):.4f} | {metrics.get('mrr@10', 0):.4f} "
        f"| {p50:.1f} | {p95:.1f} | {p99:.1f} | {size} |"
    )


TABLE_HEADER = [
    "| System | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 ms | p95 ms | p99 ms | Index bytes |",
    "|---|---|---|---|---|---|---|---|---|",
]


def main():
    parser = argparse.ArgumentParser(description="Hybrid search evaluation")
    parser.add_argument("--dataset", default="toy", help="toy | scifact | nfcorpus")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--skip-dense", action="store_true")
    parser.add_argument(
        "--index-types", default="flat,hnsw",
        help="comma-separated dense FAISS index types: flat,hnsw,ivf,ivfpq",
    )
    parser.add_argument("--rerank", action="store_true", help="add a cross-encoder rerank row (slower)")
    parser.add_argument("--rerank-pool", type=int, default=50)
    parser.add_argument("--output", default="benchmark_results.md")
    args = parser.parse_args()

    ds = load_dataset(args.dataset, data_path=args.data_path)
    report: list[str] = [
        f"# Benchmark report: {ds.name}",
        "",
        f"Corpus: {len(ds.corpus):,} documents, {len(ds.queries):,} queries "
        f"(queries with relevance judgments: {len(ds.qrels):,}).",
        "",
        "## Main results",
        "",
        *TABLE_HEADER,
    ]
    print(f"Dataset: {ds.name}  docs={len(ds.corpus)}  queries={len(ds.queries)}")

    # ---- BM25 (ours) ----
    t0 = time.perf_counter()
    bm25, idx, id_map, _rev = build_bm25(ds.corpus)
    bm25_build_s = time.perf_counter() - t0
    bm25_res, bm25_scored, bm25_lat = run_bm25(bm25, id_map, ds.queries, top_k=args.top_k)
    size_raw = idx.index_size_bytes(compressed=False)
    size_c = idx.index_size_bytes(compressed=True)
    report.append(fmt_row("BM25 (this repo)", aggregate_metrics(ds.qrels, bm25_res), bm25_lat, size_c))

    # ---- library baseline ----
    try:
        from rank_bm25 import BM25Okapi

        analyzer = SimpleAnalyzer(remove_stopwords=True, stem=False)
        doc_ids = list(ds.corpus.keys())
        lib = BM25Okapi([analyzer.analyze(t) for t in ds.corpus.values()])
        lib_res, lib_lat = {}, []
        for qid, qtext in ds.queries.items():
            t0 = time.perf_counter()
            scores = lib.get_scores(analyzer.analyze(qtext))
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: args.top_k]
            lib_lat.append((time.perf_counter() - t0) * 1000)
            lib_res[qid] = [doc_ids[i] for i in order]
        report.append(fmt_row("BM25 (rank_bm25 library)", aggregate_metrics(ds.qrels, lib_res), lib_lat))
    except ImportError:
        print("  rank_bm25 not installed - skipping library baseline")

    # ---- dense / hybrid / rerank ----
    dense_res = dense_scored = None
    dense_lat: list[float] = []
    ann_lines: list[str] = []
    if not args.skip_dense:
        exact_res = None
        for itype in [t.strip() for t in args.index_types.split(",") if t.strip()]:
            res, scored, lat, info = run_dense(ds.corpus, ds.queries, index_type=itype, top_k=args.top_k)
            if not res:
                continue
            report.append(
                fmt_row(f"Dense ({itype})", aggregate_metrics(ds.qrels, res), lat, info.get("size"))
            )
            line = f"| {itype} | {info['build_s']:.1f} | {info.get('size') or '-'} |"
            if itype == "flat":
                dense_res, dense_scored, dense_lat = res, scored, lat
                exact_res = res
                line += " 1.000 (exact) |"
            elif exact_res is not None:
                line += f" {ann_overlap(exact_res, res):.3f} |"
            else:
                line += " n/a (run flat first) |"
            ann_lines.append(line)

        if dense_res:
            hybrid_lat = [a + b for a, b in zip(bm25_lat, dense_lat, strict=False)]
            hyb = run_hybrid(bm25_scored, dense_scored, "rrf", top_k=args.top_k)
            report.append(fmt_row("Hybrid (RRF, k=60)", aggregate_metrics(ds.qrels, hyb), hybrid_lat))
            hyb_w = run_hybrid(bm25_scored, dense_scored, "weighted", alpha=0.5, top_k=args.top_k)
            report.append(
                fmt_row("Hybrid (weighted, alpha=0.5)", aggregate_metrics(ds.qrels, hyb_w), hybrid_lat)
            )
            if args.rerank:
                try:
                    rr, rr_lat = run_rerank(hyb, ds.corpus, ds.queries, pool=args.rerank_pool, top_k=args.top_k)
                    total = [a + b for a, b in zip(hybrid_lat, rr_lat, strict=False)]
                    report.append(
                        fmt_row(f"Hybrid RRF + cross-encoder (top {args.rerank_pool})",
                                aggregate_metrics(ds.qrels, rr), total)
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"  rerank failed: {e}")

    report += [
        "",
        "Latencies are per-query retrieval times on this machine (dense includes query encoding; "
        "hybrid = BM25 + dense; rerank row adds cross-encoder time). Index bytes for BM25 is the "
        "vbyte-compressed postings size.",
        "",
        "## Index size and build",
        "",
        f"- BM25 postings: raw {size_raw:,} B, compressed {size_c:,} B "
        f"(ratio {size_c / max(size_raw, 1):.2%}), build time {bm25_build_s:.2f} s",
    ]
    if ann_lines:
        report += [
            "",
            "## Dense index comparison (ANN accuracy vs the exact flat index)",
            "",
            "| Index | Build s | Bytes | Overlap@10 vs flat |",
            "|---|---|---|---|",
            *ann_lines,
        ]

    # ---- sweeps / ablations ----
    report += ["", "## BM25 k1 / b grid", "", "| k1 | b | nDCG@10 | MRR@10 |", "|---|---|---|---|"]
    for r in grid_k1_b(ds):
        report.append(f"| {r['k1']} | {r['b']} | {r.get('ndcg@10', 0):.4f} | {r.get('mrr@10', 0):.4f} |")

    report += ["", "## Stemming / stopword ablation", "", "| stem | stopwords | nDCG@10 |", "|---|---|---|"]
    for r in ablation_stem_stop(ds):
        report.append(f"| {r['stem']} | {r['stopwords']} | {r.get('ndcg@10', 0):.4f} |")

    if dense_scored:
        report += ["", "## RRF k sweep", "", "| k | nDCG@10 |", "|---|---|"]
        for r in sweep_rrf_k(bm25_scored, dense_scored, ds.qrels):
            report.append(f"| {r['rrf_k']} | {r.get('ndcg@10', 0):.4f} |")
        report += ["", "## Weighted fusion alpha sweep (alpha = BM25 weight)", "", "| alpha | nDCG@10 |", "|---|---|"]
        for r in sweep_alpha(bm25_scored, dense_scored, ds.qrels):
            report.append(f"| {r['alpha']:.2f} | {r.get('ndcg@10', 0):.4f} |")

        bm25_wins, dense_wins = error_analysis(bm25_res, dense_res, ds.qrels, ds.queries)
        report += ["", "## Error analysis", "", "### Queries where BM25 beats dense", ""]
        for e in bm25_wins:
            report.append(f"- `{e['qid']}` {e['query']!r}: BM25 MRR {e['bm25_mrr']:.2f} vs dense {e['dense_mrr']:.2f}")
        report += ["", "### Queries where dense beats BM25", ""]
        for e in dense_wins:
            report.append(f"- `{e['qid']}` {e['query']!r}: dense MRR {e['dense_mrr']:.2f} vs BM25 {e['bm25_mrr']:.2f}")
        report += ["", "Add one sentence per query on *why* (exact terminology vs paraphrase) before publishing."]

    text = "\n".join(report) + "\n"
    print(text)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
