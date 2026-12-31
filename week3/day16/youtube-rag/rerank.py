"""Reranking (PRD requirement 6).

bge-reranker-v2-m3 reranks the fused top 15 into a scored list of 15; the top
5 go to the LLM while all 15 are scored for ranking metrics. Switchable off
with a lightweight CPU fallback if p95 exceeds budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from sentence_transformers import CrossEncoder

from config import (RERANKER_FALLBACK_ENGLISH, RERANKER_FALLBACK_MULTILINGUAL,
                    RERANKER_MODEL, RERANK_FUSE_TOP)

# Small batch size to avoid CPU OOM on this machine (16 GB RAM).
RERANK_BATCH = 8


@dataclass
class RankedHit:
    id: str
    logit: float        # reranker logit (used also for refusal gating)
    payload: dict


class Reranker:
    def __init__(self, model_name: str = RERANKER_MODEL, enabled: bool = True,
                 device: str | None = None) -> None:
        self.enabled = enabled
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CrossEncoder(model_name, device=self.device) if enabled else None

    @classmethod
    def with_fallback(cls, enabled: bool = True, device: str | None = None) -> "Reranker":
        try:
            return cls(RERANKER_MODEL, enabled, device=device)
        except Exception:  # pragma: no cover - runtime fallback path
            return cls(RERANKER_FALLBACK_MULTILINGUAL, enabled, device=device)

    def rerank(self, query: str, hits, top: int = RERANK_FUSE_TOP) -> list[RankedHit]:
        if not self.enabled or not hits:
            return [RankedHit(h.id, h.score, h.payload) for h in hits[:top]]
        pairs = [(query, h.payload.get("text", "")) for h in hits[:top]]
        logits = self.model.predict(pairs, batch_size=RERANK_BATCH)
        ranked = sorted(zip(hits[:top], logits),
                        key=lambda pair: float(pair[1]), reverse=True)
        return [RankedHit(h.id, float(logit), h.payload) for h, logit in ranked]
