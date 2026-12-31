"""Retrieval (PRD requirement 5): top-30 per side, Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import dataclass

from config import DENSE_TOP, SPARSE_TOP

RRF_K = 60


@dataclass
class Hit:
    id: str
    score: float
    payload: dict


def rrf_fuse(dense_hits, sparse_hits, k: int = RRF_K) -> list[Hit]:
    """Fuse dense and sparse hit lists with Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    payloads: dict[str, dict] = {}
    for rank, hit in enumerate(dense_hits, start=1):
        scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (k + rank)
        payloads[hit.id] = hit.payload
    for rank, hit in enumerate(sparse_hits, start=1):
        scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (k + rank)
        payloads.setdefault(hit.id, hit.payload)
    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [Hit(id=pid, score=score, payload=payloads[pid]) for pid, score in fused]


def retrieve(vectorstore, dense_query: np.ndarray, sparse_query,
             top_dense: int = DENSE_TOP, top_sparse: int = SPARSE_TOP) -> list[Hit]:
    """Return RRF-fused hits for one query."""
    dense_hits = vectorstore.search_dense(dense_query, limit=top_dense)
    sparse_hits = vectorstore.search_sparse(sparse_query, limit=top_sparse)

    def to_hit(h) -> Hit:
        return Hit(id=str(h.id), score=float(h.score), payload=h.payload or {})

    return rrf_fuse([to_hit(h) for h in dense_hits],
                    [to_hit(h) for h in sparse_hits])
