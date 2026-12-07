"""Dataset loaders for evaluation.

Prefers BEIR (SciFact, NFCorpus) when installed; otherwise falls back to a
tiny built-in corpus with hand-labeled relevance so the harness always runs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Set

logger = logging.getLogger(__name__)


@dataclass
class EvalDataset:
    name: str
    corpus: Dict[str, str]          # doc_id -> text
    queries: Dict[str, str]         # query_id -> text
    qrels: Dict[str, Set[str]]      # query_id -> relevant doc_ids


def load_beir(dataset_name: str = "scifact", data_path: str | None = None) -> EvalDataset:
    """Load a BEIR dataset. Requires `pip install beir`."""
    try:
        from beir import util
        from beir.datasets.data_loader import GenericDataLoader
    except ImportError as e:
        raise ImportError(
            "beir is required for real benchmarks. Install with: pip install beir"
        ) from e

    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset_name}.zip"
    out_dir = data_path or str(Path.home() / ".cache" / "beir")
    data_path = util.download_and_unzip(url, out_dir)
    corpus, queries, qrels_raw = GenericDataLoader(data_folder=data_path).load(split="test")

    # corpus: {doc_id: {"title": ..., "text": ...}}
    texts = {
        did: f"{v.get('title', '')} {v.get('text', '')}".strip()
        for did, v in corpus.items()
    }
    # qrels: {qid: {doc_id: score}}
    qrels: Dict[str, Set[str]] = {
        qid: {did for did, rel in docs.items() if rel > 0}
        for qid, docs in qrels_raw.items()
    }
    return EvalDataset(name=dataset_name, corpus=texts, queries=queries, qrels=qrels)


def load_toy() -> EvalDataset:
    """Tiny hand-labeled set so CI and demos work offline."""
    corpus = {
        "d0": "Machine learning algorithms for information retrieval and ranking with BM25",
        "d1": "Deep neural networks and dense vector embeddings for semantic search",
        "d2": "BM25 is a probabilistic ranking function used in classical search engines",
        "d3": "Hybrid search combines lexical BM25 scores with dense retrieval methods",
        "d4": "FAISS enables efficient approximate nearest neighbor search at large scale",
        "d5": "Cross-encoder models rerank candidate documents for higher precision",
        "d6": "Agriculture crop yield prediction using satellite imagery and machine learning",
        "d7": "Food science research on protein structures nutrition and abstract indexing",
        "d8": "Porter stemmer and stopword removal in text analysis pipelines",
        "d9": "Reciprocal rank fusion merges multiple ranked lists without score normalization",
    }
    queries = {
        "q0": "hybrid search BM25 dense retrieval",
        "q1": "FAISS approximate nearest neighbor",
        "q2": "crop yield agriculture machine learning",
        "q3": "cross encoder reranking documents",
        "q4": "reciprocal rank fusion",
    }
    qrels = {
        "q0": {"d3", "d0", "d2"},
        "q1": {"d4"},
        "q2": {"d6"},
        "q3": {"d5"},
        "q4": {"d9", "d3"},
    }
    return EvalDataset(name="toy", corpus=corpus, queries=queries, qrels=qrels)


def load_dataset(name: str = "toy", data_path: str | None = None) -> EvalDataset:
    name = name.lower()
    if name == "toy":
        return load_toy()
    try:
        return load_beir(name, data_path=data_path)
    except Exception as e:
        logger.warning("BEIR load failed (%s); falling back to toy dataset", e)
        return load_toy()
