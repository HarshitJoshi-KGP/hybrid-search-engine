"""Dense retrieval with sentence-transformers + FAISS."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


class DenseRetriever:
    """Wraps a sentence-transformer model and a FAISS index.

    All indexes use inner-product on L2-normalized vectors (= cosine).
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_type: str = "flat",  # flat | hnsw | ivf | ivfpq
        dim: Optional[int] = None,
    ):
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers is required for dense retrieval")
        self.model = SentenceTransformer(model_name)
        self.dim = dim or self.model.get_sentence_embedding_dimension()
        self.index_type = index_type.lower()
        self.index = None
        self.doc_ids: List[int] = []

    def _build_index(self, embeddings: np.ndarray):
        if faiss is None:
            raise ImportError("faiss-cpu is required")
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        # Normalize FIRST so IVF training and HNSW both see unit vectors
        faiss.normalize_L2(embeddings)

        if self.index_type == "flat":
            self.index = faiss.IndexFlatIP(self.dim)
        elif self.index_type == "hnsw":
            # Explicit inner-product metric (default is L2)
            self.index = faiss.IndexHNSWFlat(self.dim, 32, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = 200
            self.index.hnsw.efSearch = 64
        elif self.index_type in ("ivf", "ivfflat"):
            quantizer = faiss.IndexFlatIP(self.dim)
            nlist = min(100, max(1, embeddings.shape[0] // 10))
            self.index = faiss.IndexIVFFlat(
                quantizer, self.dim, nlist, faiss.METRIC_INNER_PRODUCT
            )
            self.index.train(embeddings)
            self.index.nprobe = min(10, nlist)
        elif self.index_type == "ivfpq":
            quantizer = faiss.IndexFlatIP(self.dim)
            nlist = min(100, max(1, embeddings.shape[0] // 10))
            # M must divide dim; 16 is a common choice for 384-d MiniLM
            m = 16 if self.dim % 16 == 0 else 8
            self.index = faiss.IndexIVFPQ(
                quantizer, self.dim, nlist, m, 8, faiss.METRIC_INNER_PRODUCT
            )
            self.index.train(embeddings)
            self.index.nprobe = min(10, nlist)
        else:
            raise ValueError(f"Unknown index_type: {self.index_type}")

        self.index.add(embeddings)

    def index_documents(self, doc_ids: List[int], texts: List[str], batch_size: int = 64):
        self.doc_ids = list(doc_ids)
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True,
        )
        self._build_index(embeddings)

    def add_documents(self, doc_ids: list[int], texts: list[str], batch_size: int = 64) -> None:
        """Incrementally add documents to an existing index (flat, HNSW, IVF, IVF-PQ)."""
        if not doc_ids:
            return
        if self.index is None:
            self.index_documents(doc_ids, texts, batch_size=batch_size)
            return
        embeddings = self.model.encode(
            texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True
        )
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.doc_ids.extend(int(d) for d in doc_ids)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        if self.index is None or not self.doc_ids:
            return []
        q_emb = self.model.encode([query], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(q_emb)
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = getattr(self.index, "nprobe", 10)
        scores, indices = self.index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0:
                continue
            results.append((self.doc_ids[int(idx)], float(score)))
        return results
