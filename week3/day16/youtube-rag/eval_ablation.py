"""M4 ablation table: dense-only -> hybrid -> hybrid+reranker -> hybrid+reranker+refusal.

Configurations:
  A. Dense-only (baseline)
  B. Hybrid = dense + BM25 sparse + RRF fusion
  C. Hybrid + reranker (bge-reranker-v2-m3, top-15 scored)
  D. Hybrid + reranker + refusal gating (calibrated on tune split only)

Reports Recall@5/10/30, MRR@10, nDCG@10, p50/p95 latency per split.
For config D, also reports false-refusal rate (answerable) and correct-refusal rate (unanswerable).
Refusal gate is calibrated on tune split only, using answerable tune questions (label=False)
plus unanswerable calibration questions (label=True).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataclasses import dataclass

from answer import Answerer, RefusalGate
from config import DENSE_MODEL, RERANKER_MODEL, ensure_dirs
from embed import Embedder
from eval import chunk_hits_gt, load_golden_set, run
from rerank import Reranker
from retrieve import Hit, retrieve
from vectorstore import VectorStore


@dataclass
class Hit:
    id: str
    score: float
    payload: dict


@dataclass
class RankedHit:
    id: str
    logit: float
    payload: dict


def to_ranked(hits, reranker, query, top: int = 15):
    """Return ranked hits with logits."""
    if not reranker.enabled or not hits:
        return [RankedHit(h.id, h.score, h.payload) for h in hits[:top]]
    pairs = [(query, h.payload.get("text", "")) for h in hits[:top]]
    logits = reranker.model.predict(pairs, batch_size=8)
    ranked = sorted(zip(hits[:top], logits), key=lambda pair: float(pair[1]), reverse=True)
    return [RankedHit(h.id, float(logit), h.payload) for h, logit in ranked]


class AblationRunner:
    def __init__(self, golden_set: list[dict], calibration: list[dict]):
        ensure_dirs()
        self.golden_set = golden_set
        self.calibration = calibration
        self.embedder = Embedder(model_name=DENSE_MODEL)
        self.vs = VectorStore(dense_dim=self.embedder.dim)
        self.reranker = Reranker(RERANKER_MODEL, enabled=True)
        self.gate = RefusalGate()
        self.answerer = Answerer(self.gate)

    # --- Config A: Dense-only -------------------------------------------------
    def retrieve_dense_only(self, query: str) -> list[Hit]:
        q_vec = self.embedder.encode_queries([query])[0]
        points = self.vs.search_dense(q_vec, limit=30)
        return [Hit(id=str(p.id), score=float(p.score), payload=p.payload or {}) for p in points]

    # --- Config B: Hybrid (dense + sparse + RRF) ------------------------------
    def retrieve_hybrid(self, query: str) -> list[Hit]:
        q_dense = self.embedder.encode_queries([query])[0]
        sparse = self.vs.encode_sparse(query)
        return retrieve(self.vs, q_dense, sparse)

    # --- Config C: Hybrid + reranker ------------------------------------------
    def retrieve_hybrid_rerank(self, query: str) -> list[Hit]:
        hits = self.retrieve_hybrid(query)
        ranked = to_ranked(hits, self.reranker, query, top=15)
        return [Hit(id=h.id, score=h.logit, payload=h.payload) for h in ranked]

    # --- Config D: Hybrid + reranker + refusal gating -------------------------
    def retrieve_hybrid_rerank_refuse(self, query: str) -> list[Hit]:
        hits = self.retrieve_hybrid(query)
        ranked = to_ranked(hits, self.reranker, query, top=15)
        top5 = ranked[:5]
        if top5 and self.gate.should_refuse("bge-reranker-v2-m3", top5[0].logit):
            return []  # refused
        return [Hit(id=h.id, score=h.logit, payload=h.payload) for h in ranked]

    def calibrate_gate(self):
        """Calibrate refusal gate on tune split only.

        Answerable tune questions → label=False (should NOT refuse)
        Unanswerable calibration questions → label=True (should refuse)
        """
        tune_answerable = [q for q in self.golden_set if q["split"] == "tune"]
        unanswerable = [q for q in self.calibration if q["split"] == "tune"]

        logits: list[float] = []
        labels: list[bool] = []  # True = should refuse

        # Answerable tune questions: label=False
        for q in tune_answerable:
            hits = self.retrieve_hybrid(query=q["question"])
            ranked = to_ranked(hits, self.reranker, q["question"], top=15)
            if ranked:
                logits.append(ranked[0].logit)
                labels.append(False)

        # Unanswerable calibration questions: label=True
        for q in unanswerable:
            hits = self.retrieve_hybrid(query=q["question"])
            ranked = to_ranked(hits, self.reranker, q["question"], top=15)
            if ranked:
                logits.append(ranked[0].logit)
                labels.append(True)

        if logits:
            self.gate.calibrate("bge-reranker-v2-m3", logits, labels)
            threshold = self.gate.thresholds.get("bge-reranker-v2-m3", 0.0)
            print(f"  Calibrated gate: threshold={threshold:.4f}")
            print(f"  Answerable tune logits (label=False): {[round(l, 4) for l in logits[:len(tune_answerable)]]}")
            print(f"  Unanswerable logits (label=True): {[round(l, 4) for l in logits[len(tune_answerable):]]}")
            print(f"  Labels: {labels}")
        else:
            print("  No logits for calibration")


def summarize(results, label: str) -> None:
    print(f"\n=== {label} ===")
    for split in ("tune", "held_out"):
        r = results[split]
        print(f"  {split} ({r['n_questions']} questions):")
        for k in (5, 10, 30):
            print(f"    Recall@{k}: {r[f'recall@{k}']*100:.1f}%  ({r[f'count_{k}']})")
        print(f"    MRR@10:  {r['mrr@10']:.4f}   nDCG@10: {r['ndcg@10']:.4f}")
        print(f"    p50: {r['p50_latency_s']}s   p95: {r['p95_latency_s']}s")


def refusal_rates(runner, gate, questions, label: str) -> None:
    """Report refusal rate on a set of questions."""
    refused = 0
    total = 0
    for q in questions:
        hits = runner.retrieve_hybrid(query=q["question"])
        ranked = to_ranked(hits, runner.reranker, q["question"], top=15)
        top5 = ranked[:5]
        if top5 and gate.should_refuse("bge-reranker-v2-m3", top5[0].logit):
            refused += 1
        total += 1
    print(f"  {label}: refused {refused}/{total} ({refused/total*100:.1f}%)")


def main() -> None:
    golden_set = load_golden_set("golden_set.json")
    with open("calibration_questions.json", encoding="utf-8") as f:
        calibration = json.load(f)

    runner = AblationRunner(golden_set, calibration)

    # Calibrate refusal gate on tune split only
    print("Calibrating refusal gate on tune split...")
    runner.calibrate_gate()

    configs = [
        ("A. Dense-only", runner.retrieve_dense_only),
        ("B. Hybrid (dense+BM25+RRF)", runner.retrieve_hybrid),
        ("C. Hybrid + reranker", runner.retrieve_hybrid_rerank),
        ("D. Hybrid + reranker + refusal", runner.retrieve_hybrid_rerank_refuse),
    ]

    for label, fn in configs:
        results = run(golden_set, fn, k_values=(5, 10, 30))
        summarize(results, label)

    # Refusal analysis for config D
    print("\n=== REFUSAL ANALYSIS (config D) ===")
    tune_answerable = [q for q in golden_set if q["split"] == "tune"]
    held_out_answerable = [q for q in golden_set if q["split"] == "held_out"]
    unanswerable = [q for q in calibration if q["split"] == "tune"]

    refusal_rates(runner, runner.gate, tune_answerable, "False refusals on tune answerable")
    refusal_rates(runner, runner.gate, held_out_answerable, "False refusals on held_out answerable")
    refusal_rates(runner, runner.gate, unanswerable, "Correct refusals on unanswerable")

    # Ablation table summary (held-out)
    print("\n=== ABLATION TABLE (held-out split) ===")
    print(f"{'Config':<42} {'R@5':>6} {'R@10':>6} {'R@30':>6} {'MRR@10':>8} {'nDCG@10':>8} {'p95(s)':>7}")
    for label, fn in configs:
        results = run(golden_set, fn, k_values=(5, 10, 30))
        r = results["held_out"]
        print(f"{label:<42} {r['recall@5']*100:>5.1f}% {r['recall@10']*100:>5.1f}% "
              f"{r['recall@30']*100:>5.1f}% {r['mrr@10']:>7.4f} {r['ndcg@10']:>7.4f} {r['p95_latency_s']:>7}")


if __name__ == "__main__":
    main()
