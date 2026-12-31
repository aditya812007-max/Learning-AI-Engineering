"""Evaluation runner (PRD section 7).

Golden set: 90 hand-verified questions (48 tune / 42 held out). All final
metrics are computed on the held-out set only, with exact counts reported
alongside percentages.

Hit definition: a returned chunk overlaps a ground-truth time range by at
least 50% of the ground-truth span or >= 15 seconds (whichever is smaller).
If a question has multiple valid ranges, hitting any one counts.
"""

from __future__ import annotations

import json
import statistics
import time
from typing import Callable

from retrieve import Hit


def load_golden_set(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def chunk_hits_gt(chunk_start: float, chunk_end: float,
                  gt_ranges: list[list[float]]) -> bool:
    for gt_start, gt_end in gt_ranges:
        gt_span = gt_end - gt_start
        threshold = min(0.5 * gt_span, 15.0)
        overlap = max(0.0, min(chunk_end, gt_end) - max(chunk_start, gt_start))
        if overlap >= threshold:
            return True
    return False


def recall_at_k(retrieved: list[Hit], gt_ranges: list[list[float]], k: int) -> bool:
    return any(chunk_hits_gt(h.payload.get("start", 0), h.payload.get("end", 0), gt_ranges)
               for h in retrieved[:k])


def mrr_at_k(retrieved: list[Hit], gt_ranges: list[list[float]], k: int) -> float:
    for rank, h in enumerate(retrieved[:k], start=1):
        if chunk_hits_gt(h.payload.get("start", 0), h.payload.get("end", 0), gt_ranges):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[Hit], gt_ranges: list[list[float]], k: int) -> float:
    dcg = 0.0
    for rank, h in enumerate(retrieved[:k], start=1):
        rel = 1.0 if chunk_hits_gt(h.payload.get("start", 0), h.payload.get("end", 0), gt_ranges) else 0.0
        dcg += rel / (2 ** rank)  # rank starts at 1 -> log2(rank+1) with 2**rank approx
    idcg = sum(1.0 / (2 ** r) for r in range(1, min(len(gt_ranges), k) + 1)) or 1.0
    return dcg / idcg


def pct_latency(latencies: list[float]) -> dict[str, float]:
    return {
        "p50": statistics.median(latencies),
        "p95": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else 0.0,
    }


def run(golden_set: list[dict], retrieve_fn: Callable[[str], list[Hit]],
        k_values: tuple[int, ...] = (5, 10, 30)) -> dict:
    """Run one retrieval configuration over the golden set.

    retrieve_fn(query) -> list[Hit] (already fused/reranked as applicable).
    Returns per-metric results split by tune/held-out.
    """
    results: dict[str, dict] = {"tune": {}, "held_out": {}}
    latencies: dict[str, list[float]] = {"tune": [], "held_out": []}
    for item in golden_set:
        split = item["split"]
        start = time.perf_counter()
        hits = retrieve_fn(item["question"])
        latencies[split].append(time.perf_counter() - start)
        gt = item["time_ranges"]
        for k in k_values:
            key = f"recall@{k}"
            results[split].setdefault(key, []).append(
                1.0 if recall_at_k(hits, gt, k) else 0.0)
        results[split].setdefault("mrr@10", []).append(mrr_at_k(hits, gt, 10))
        results[split].setdefault("ndcg@10", []).append(ndcg_at_k(hits, gt, 10))

    def summarize(split: str) -> dict:
        out = {f"count_{k.split('@')[1]}": len(v) for k, v in results[split].items()
               if k.startswith("recall@")}
        for key, values in results[split].items():
            if key.startswith("recall@"):
                out[key] = round(sum(values) / len(values), 4) if values else 0.0
            else:
                out[key] = round(sum(values) / len(values), 4) if values else 0.0
        out["p50_latency_s"] = round(pct_latency(latencies[split])["p50"], 3)
        out["p95_latency_s"] = round(pct_latency(latencies[split])["p95"], 3)
        out["n_questions"] = len([i for i in golden_set if i["split"] == split])
        return out

    return {"tune": summarize("tune"), "held_out": summarize("held_out")}


def counts_from_boolean(results: dict, key: str) -> str:
    """Report exact counts alongside percentages (PRD requirement)."""
    n = results["n_questions"]
    hits = round(results[key] * n)
    return f"{hits}/{n} ({results[key]*100:.1f}%)"
