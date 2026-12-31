"""Dense-only baseline evaluation for M3.

Runs dense-only retrieval (no BM25, no RRF, no reranker) over the golden set
and reports Recall@5/10/30, MRR@10, nDCG@10, p50/p95 latency per split.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataclasses import dataclass

import numpy as np

from config import DENSE_MODEL, QDRANT_COLLECTION, ensure_dirs
from embed import Embedder
from eval import load_golden_set, run
from vectorstore import VectorStore


@dataclass
class Hit:
    id: str
    score: float
    payload: dict


def main() -> None:
    ensure_dirs()
    golden_set = load_golden_set("golden_set.json")

    embedder = Embedder(model_name=DENSE_MODEL)
    vs = VectorStore(dense_dim=embedder.dim)

    def retrieve_dense_only(query: str) -> list[Hit]:
        q_vec = embedder.encode_queries([query])[0]
        points = vs.search_dense(q_vec, limit=30)
        return [Hit(id=str(p.id), score=float(p.score), payload=p.payload or {}) for p in points]

    results = run(golden_set, retrieve_dense_only, k_values=(5, 10, 30))

    print("\n=== DENSE-ONLY BASELINE (M3) ===\n")
    for split in ("tune", "held_out"):
        r = results[split]
        print(f"--- {split} ({r['n_questions']} questions) ---")
        for k in (5, 10, 30):
            print(f"  Recall@{k}: {r[f'recall@{k}']*100:.1f}%  ({r[f'count_{k}']})")
        print(f"  MRR@10:  {r['mrr@10']:.4f}")
        print(f"  nDCG@10: {r['ndcg@10']:.4f}")
        print(f"  p50 latency: {r['p50_latency_s']}s  p95 latency: {r['p95_latency_s']}s")
        print()


if __name__ == "__main__":
    main()
