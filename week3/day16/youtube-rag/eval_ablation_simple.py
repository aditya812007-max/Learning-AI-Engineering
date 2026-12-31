"""M4 ablation: configs A (dense-only) and B (hybrid) — no reranker needed.

These are the fast configs. Reranker configs (C, D) are memory-intensive on
this machine; run separately with eval_reranker.py if needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataclasses import dataclass

from answer import Answerer, RefusalGate
from config import DENSE_MODEL, ensure_dirs
from embed import Embedder
from eval import load_golden_set, run
from retrieve import Hit, retrieve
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

    def retrieve_hybrid(query: str) -> list[Hit]:
        q_dense = embedder.encode_queries([query])[0]
        sparse = vs.encode_sparse(query)
        return retrieve(vs, q_dense, sparse)

    configs = [
        ("A. Dense-only", retrieve_dense_only),
        ("B. Hybrid (dense+BM25+RRF)", retrieve_hybrid),
    ]

    print("\n=== M4 ABLATION — CONFIGS A & B ===\n")
    for label, fn in configs:
        results = run(golden_set, fn, k_values=(5, 10, 30))
        for split in ("tune", "held_out"):
            r = results[split]
            print(f"--- {label} | {split} ({r['n_questions']} questions) ---")
            for k in (5, 10, 30):
                print(f"  Recall@{k}: {r[f'recall@{k}']*100:.1f}%  ({r[f'count_{k}']})")
            print(f"  MRR@10:  {r['mrr@10']:.4f}   nDCG@10: {r['ndcg@10']:.4f}")
            print(f"  p50: {r['p50_latency_s']}s   p95: {r['p95_latency_s']}s")
            print()

    # Summary table
    print("=== SUMMARY TABLE ===")
    print(f"{'Config':<35} {'Split':<12} {'R@5':>6} {'R@10':>6} {'R@30':>6} {'MRR@10':>8} {'nDCG@10':>8} {'p95(s)':>7}")
    for label, fn in configs:
        results = run(golden_set, fn, k_values=(5, 10, 30))
        for split in ("tune", "held_out"):
            r = results[split]
            print(f"{label:<35} {split:<12} {r['recall@5']*100:>5.1f}% {r['recall@10']*100:>5.1f}% "
                  f"{r['recall@30']*100:>5.1f}% {r['mrr@10']:>7.4f} {r['ndcg@10']:>7.4f} {r['p95_latency_s']:>7}")


if __name__ == "__main__":
    main()
