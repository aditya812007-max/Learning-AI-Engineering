"""Answering + refusal gating (PRD requirements 7 and 9).

Free-tier Groq LLM, answer using only retrieved chunks, cite timestamps,
refuse when evidence is weak. Refusal is gated on the reranker logit,
calibrated separately per reranker on the tuning split only. No refusal
metrics are applied to no-reranker ablations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from groq import Groq

from config import GROQ_API_KEY, GROQ_MODEL, RERANK_SEND_TO_LLM

SYSTEM_PROMPT = (
    "You answer concept questions about DSA lecture videos using ONLY the "
    "retrieved transcript chunks below. Each chunk carries a video title and "
    "start/end seconds. Cite every claim with [1], [2], ... matching the "
    "chunk numbers. If the chunks do not contain enough evidence, say so "
    "plainly and refuse to answer — do not hallucinate. "
    "Keep answers short, the way a student would want them."
)

REFUSAL_PROMPT_TEMPLATE = (
    "Question: {query}\n\n"
    "Retrieved chunks (top {n}):\n{chunks}\n\n"
    "Answer with citations, or refuse if the evidence is weak."
)


@dataclass
class Answer:
    text: str
    citations: list[dict] = field(default_factory=list)  # {video_id, title, start, end}
    refused: bool = False


class RefusalGate:
    """Refuse when the reranker logit falls below a per-reranker threshold."""

    def __init__(self) -> None:
        self.thresholds: dict[str, float] = {}

    def calibrate(self, reranker_name: str, logits: list[float],
                  refused_labels: list[bool]) -> None:
        """Pick the threshold with the best F1 on the tuning split only."""
        best_t, best_f1 = 0.0, -1.0
        for t in sorted(set(logits)):
            tp = fp = fn = 0
            for logit, label in zip(logits, refused_labels):
                pred = logit < t
                if pred and label:
                    tp += 1
                elif pred and not label:
                    fp += 1
                elif not pred and label:
                    fn += 1
            denom = 2 * tp + fp + fn
            f1 = 2 * tp / denom if denom else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, t
        self.thresholds[reranker_name] = best_t

    def should_refuse(self, reranker_name: str, logit: float) -> bool:
        return logit < self.thresholds.get(reranker_name, 0.0)


class Answerer:
    def __init__(self, gate: RefusalGate) -> None:
        self.client = Groq(api_key=GROQ_API_KEY)
        self.gate = gate

    def answer(self, query: str, hits, reranker_name: str,
               refused_label: bool | None = None) -> Answer:
        top_hits = hits[:RERANK_SEND_TO_LLM]
        if not top_hits or self.gate.should_refuse(reranker_name, top_hits[0].logit):
            return Answer(text="I could not find enough evidence in the lectures to answer that.",
                          citations=[], refused=True)

        chunks_text = []
        citations = []
        for i, h in enumerate(top_hits, start=1):
            p = h.payload
            chunks_text.append(
                f"[{i}] ({p.get('title')}, {p.get('start')}s–{p.get('end')}s) {p.get('text', '')}")
            citations.append({
                "video_id": p.get("video_id"),
                "title": p.get("title"),
                "start": p.get("start"),
                "end": p.get("end"),
            })

        user_prompt = REFUSAL_PROMPT_TEMPLATE.format(
            query=query, n=len(chunks_text),
            chunks="\n\n".join(chunks_text))
        resp = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return Answer(text=(resp.choices[0].message.content or "").strip(),
                      citations=citations, refused=False)
