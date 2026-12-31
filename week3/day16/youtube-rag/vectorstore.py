"""Storage (PRD requirement 4): Qdrant cloud, dense + BM25 sparse vectors.

Sparse vectors generated with fastembed (Qdrant/bm25); Qdrant's IDF modifier
is enabled on the sparse vector config. Tokenizer is tested on real
transcripts in M1 because fastembed defaults are English.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import numpy as np
from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    Modifier,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

# Load .env from the root AI_ENGINEER_COURSE folder (two levels up)
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=env_path)

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "youtube-rag")

if not QDRANT_URL or not QDRANT_API_KEY:
    raise ValueError(f"Missing QDRANT_URL or QDRANT_API_KEY. Checked: {env_path}")

SPARSE_MODEL = "Qdrant/bm25"


class VectorStore:
    def __init__(self, dense_dim: int) -> None:
        self.client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        self.sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
        self._ensure_collection(dense_dim)

    def _ensure_collection(self, dense_dim: int) -> None:
        if self.client.collection_exists(QDRANT_COLLECTION):
            return
        self.client.recreate_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config={
                "dense": VectorParams(size=dense_dim, distance=Distance.COSINE),
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(modifier=Modifier.IDF),
            },
        )

    def encode_sparse(self, text: str):
        return next(self.sparse_model.embed([text]))

    def upsert(
        self,
        ids: Iterable[str | int],
        dense_vectors: Iterable[np.ndarray],
        sparse_vectors: Iterable,
        payloads: Iterable[dict],
    ) -> None:
        points = [
            PointStruct(
                id=pid,
                vector={
                    "dense": d_vec.tolist() if isinstance(d_vec, np.ndarray) else d_vec,
                    "sparse": SparseVector(
                        indices=[int(i) for i in s_vec.indices],
                        values=[float(v) for v in s_vec.values],
                    ),
                },
                payload=payload,
            )
            for pid, d_vec, s_vec, payload in zip(
                ids, dense_vectors, sparse_vectors, payloads
            )
        ]
        if points:
            self.client.upsert(collection_name=QDRANT_COLLECTION, points=points)

    def _search(self, vector_name: str, vector, limit: int):
        if vector_name == "dense":
            query = list(vector)
        else:
            query = SparseVector(
                indices=[int(i) for i in vector.indices],
                values=[float(v) for v in vector.values],
            )
        return self.client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=query,
            using=vector_name,
            limit=limit,
            with_payload=True,
        ).points

    def search_dense(self, vector: np.ndarray, limit: int = 30):
        return self._search("dense", vector.tolist(), limit)

    def search_sparse(self, sparse, limit: int = 30):
        return self._search("sparse", sparse, limit)
