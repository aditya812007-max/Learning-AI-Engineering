"""Test: what happens with an unrelated question (not about the 5 videos)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataclasses import dataclass

from answer import Answerer, RefusalGate
from config import DENSE_MODEL, QDRANT_COLLECTION, ensure_dirs
from embed import Embedder
from rerank import Reranker
from retrieve import Hit, retrieve
from vectorstore import VectorStore


@dataclass
class Hit:
    id: str
    score: float
    payload: dict


def main() -> None:
    ensure_dirs()
    embedder = Embedder(model_name=DENSE_MODEL)
    vs = VectorStore(dense_dim=embedder.dim)
    reranker = Reranker.with_fallback(enabled=True)
    gate = RefusalGate()  # NOT calibrated — threshold defaults to 0.0
    answerer = Answerer(gate)

    unrelated = "How do I bake a chocolate cake?"

    print(f"Query: {unrelated!r}")
    print(f"Reranker: {reranker.model_name}")
    print(f"Gate thresholds: {gate.thresholds} (empty = not calibrated)\n")

    q_dense = embedder.encode_queries([unrelated])[0]
    sparse_query = vs.encode_sparse(unrelated)
    hits = retrieve(vs, q_dense, sparse_query)
    print(f"Retrieved {len(hits)} fused hits")
    for i, h in enumerate(hits[:5], 1):
        p = h.payload
        print(f"  {i}. score={h.score:.4f} | {p.get('title', '?')[:50]} | {p.get('start', 0):.0f}s–{p.get('end', 0):.0f}s | {p.get('text', '')[:60]}...")

    ranked = reranker.rerank(unrelated, hits)
    print(f"\nAfter reranking (top {len(ranked)}):")
    for i, h in enumerate(ranked[:5], 1):
        print(f"  {i}. logit={h.logit:.4f} | {h.payload.get('title', '?')[:50]}")

    answer = answerer.answer(unrelated, ranked, reranker.model_name)
    print(f"\nAnswer: {answer.text}")
    print(f"Refused: {answer.refused}")


if __name__ == "__main__":
    main()
