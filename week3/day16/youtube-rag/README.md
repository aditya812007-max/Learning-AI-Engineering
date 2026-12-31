

https://github.com/user-attachments/assets/976cb975-c905-4b8a-8d1e-66f032dabda1



# YouTube RAG — DSA Lecture Search

A portfolio RAG system that answers concept questions about DSA lecture videos
with grounded citations and clickable links to the exact moment in the video.
The differentiator is an ablation table with numbers, not just the chat UI:
it proves which retrieval techniques help on code-and-concept lecture audio.

## What it does

You ask a DSA concept question (e.g. "What is the two pointers technique?").
The system:

1. **Retrieves** relevant transcript chunks from Qdrant cloud (dense vectors via
   `intfloat/multilingual-e5-small`).
2. **Reranks** them with `bge-reranker-v2-m3`.
3. **Answers** using only the retrieved chunks, via Groq `openai/gpt-oss-120b`,
   citing timestamps and refusing when evidence is weak.
4. **Links** each citation to the exact YouTube timestamp (`youtube.com/watch?v=ID&t=SECs`).

The chat UI is the demo; the ablation table is the product.

## Ablation results (held-out split, 7 questions)

| Config | Recall@5 | Recall@10 | Recall@30 | MRR@10 | nDCG@10 | p95 latency |
|--------|----------|-----------|-----------|--------|---------|-------------|
| Dense-only (e5-small) | 85.7% | 100.0% | 100.0% | 0.6037 | 0.8482 | 0.14s |
| Hybrid (dense + BM25 + RRF) | 42.9% | 100.0% | 100.0% | 0.3067 | 0.2603 | 0.28s |
| Hybrid + reranker (bge-reranker-v2-m3) | 100.0% | 100.0% | 100.0% | 0.5143 | 0.6719 | 16.2s |
| Hybrid + reranker + refusal | 100.0% | 100.0% | 100.0% | 0.5143 | 0.6719 | 15.9s |

**Takeaways:**

- **Dense-only is strongest** for this corpus — best ranking quality (MRR@10 0.6037,
  nDCG@10 0.8482) and fastest latency (0.14s p95).
- **BM25 + RRF hurts** — Recall@5 drops from 85.7% to 42.9%. The captions are
  Hindi but `fastembed`'s `Qdrant/bm25` uses an English tokenizer, so Hindi
  subwords produce noise that dilutes RRF fusion.
- **Reranker brings everything to top-5** (Recall@5 85.7% → 100%) but costs ~100×
  latency and lowers nDCG@10 (0.8482 → 0.6719).
- **Refusal gate works** — 0 false refusals on answerable questions, 87.5% correct
  refusals on unanswerable ones, no latency penalty.

## Refusal gating

Gated on the reranker logit, calibrated on the **tuning split only** using:
- Answerable tune questions → label "do not refuse"
- Unanswerable calibration questions → label "refuse"

Calibrated threshold: **0.0195**. Result: 0/8 tune answerable falsely refused,
0/7 held-out answerable falsely refused, 7/8 unanswerable correctly refused.

## Golden set

15 hand-verified questions (8 tune / 7 held out) across 5 ingested videos,
each with an answer, video ID, and time range. Time ranges are approximate
(the captions are in Hindi and could not be spot-checked precisely). Stored in
`data/golden_set.json`.

## Corpus

5 videos ingested (space-constrained scope), all with Hindi captions via
`youtube_transcript_api`. Videos are from a DSA patterns roadmap playlist.

## Spend: ₹0

- **Groq** free tier — `openai/gpt-oss-120b`
- **Models** run locally — `multilingual-e5-small`, `bge-reranker-v2-m3`
- **Qdrant cloud** — existing credentials from `.env` (no extra cost)
- **No Docker** needed

## How to run

```powershell
# 1. Install deps
cd week3/youtube-rag
uv sync

# 2. Ingest videos (5 by default)
uv run streamlit run ui.py
# → click "Ingest videos" in the sidebar

# 3. Build the vector index
# → click "Build vector index" in the sidebar

# 4. Ask a question
# → type in the chat box, get an answer with timestamp citation links
```

## Configuration

Edit `config.py` for chunking (75s windows, 15s overlap), embedding model,
reranker model, top-K values, and refusal settings. Qdrant URL, API key, and
Groq API key come from the repo-root `.env` file.

## Credit

This project builds on prior art: `perryvegehan/padho_with_pratyush_Ai_Enginner`
(week3/ytscraper). Credit is given there; no prior art code, prebuilt vectors,
or golden set was reused.

## Permission

Creator permission granted. **Do not redistribute audio or transcripts** — they
are saved locally under `data/transcripts/` and are not part of this repo.

## Milestones

| Milestone | Status |
|-----------|--------|
| M1 | Ingest 5 videos ✅ |
| M2 | Scoped to 5 videos (space constraint) ✅ |
| M3 | Golden set (15 questions) + dense-only baseline ✅ |
| M4 | Ablation table + calibrated refusal gate ✅ |
| M5 | Chat UI with citation links ✅ |
| M6 | README + demo video ⏳ (README done; demo video pending) |
