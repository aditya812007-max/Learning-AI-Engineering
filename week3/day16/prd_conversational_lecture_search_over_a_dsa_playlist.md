# PRD: Conversational Lecture Search over a DSA Playlist

Owner: Adi · Status: Locked v3 (Start M1) · Date: 31 Dec 2026

## 1. Problem

Students and working professionals revising DSA cannot easily find where a concept was explained in a long lecture playlist. They need a grounded answer and a link to the exact moment.

## 2. Goal and differentiator

A portfolio RAG system that **proves with numbers** which retrieval techniques help on code-and-concept lecture audio. The chat UI is the demo; the ablation table is the product.

**Prior art:** `perryvegehan/padho_with_pratyush_Ai_Enginner` (`week3/ytscraper`), by the playlist's creator. Its DeepWiki docs describe Whisper transcription, timestamped chunks, dense search with title boosting, Qdrant and grounded citations. This project adds BM25 hybrid search, cross-encoder reranking, follow-up handling and a published comparison. Do not reuse its code, prebuilt vectors or golden set. Credit it in the README.

## 3. Corpus

* Source: https://www.youtube.com/playlist?list=PLbJhGqY-mq47k_WLUtzVjmarUm1EuXPj2 (listed as 128 videos)
* v1: 30 videos covering at least 4 topics. Expand only after section 8 is met.
* Static snapshot. No automatic syncing.

## 4. Users and core stories

* Ask a concept question and get an answer with timestamp links.
* Ask a follow-up ("what about its time complexity?") without restating the topic.
* Be told plainly when the lectures do not cover something.

## 5. Functional requirements

1. **Ingestion:** fetch captions if usable, else transcribe with `faster-whisper` (local or free Colab GPU). Save raw transcripts once. Re-runs skip finished videos.
2. **Chunking:** time-based, starting at 75 s with 15 s overlap (same as prior art, as a baseline). Store video ID, title, start, end.
3. **Embeddings:** `multilingual-e5-small`, run locally. Compare against `bge-m3`. **Prefix requirement:** prepend `query: ` to queries and `passage: ` to chunks before encoding with `multilingual-e5-small`.
4. **Storage:** Qdrant, local mode, with dense and sparse (BM25) vectors. BM25 sparse vectors will be generated using `fastembed` (`Qdrant/bm25`) with **Qdrant's IDF modifier enabled** on the sparse vector config. Test the tokenizer on real transcripts in M1, as defaults are English.
5. **Retrieval:** top 30 from each, fused with Reciprocal Rank Fusion (RRF).
6. **Reranking:** `bge-reranker-v2-m3`, local, reranking fused **top 15** to a scored list of 15. Send the **top 5** to the LLM, while scoring the **full 15** for ranking metrics. Switchable off. Lightweight fallback if p95 exceeds budget on CPU: `mmarco-mMiniLMv2-L12-H384-v1` (multilingual) or `ms-marco-MiniLM-L-6-v2` (if transcripts are mostly English).
7. **Refusal gating:** Because RRF discards raw score magnitude and a cosine gate can reject valid BM25 exact-term matches, **do not apply refusal metrics to no-reranker ablations**. When reranking is enabled, gate refusals using the **reranker logit score**, calibrated **separately for each reranker** on the tuning split only.
8. **Conversation:** rewrite follow-ups into standalone queries using recent turns.
9. **Answering:** free-tier LLM (Groq), use only retrieved chunks, cite timestamps, refuse when evidence is weak. Model name set in config.
10. **UI:** Streamlit chat with clickable timestamp links.

## 6. Non-goals

Public hosting, user accounts, arbitrary channels, agents, live data, fine-tuning, reading code or diagrams from video frames, cross-video comparison questions in v1.

## 7. Evaluation

**Golden set:** 90 questions, all hand-verified.

| Type | Tune | Held out |
| --- | --- | --- |
| Direct | 25 | 20 |
| Exact-term | 4 | 6 |
| Follow-up | 9 | 6 |
| Unanswerable | 10 | 10 |
| **Total** | **48** | **42** |

* Each answerable item: question, short answer, video ID, correct time range(s).
* LLM drafts are allowed, but rewrite them the way a confused student would ask.
* All final metrics and refusal targets are evaluated on the **held-out set only**. Always report exact counts alongside percentages.

**Hit definition:** A retrieval hit means a returned chunk overlaps a ground-truth time range by **at least 50% of the ground-truth span or ≥ 15 seconds** (whichever is smaller). If a question has **multiple valid time ranges, hitting any one counts** (comparison questions requiring multiple ranges are out of scope for v1).

**Ablation (same questions each time):** BM25 only → dense only → hybrid → hybrid + reranker.

* Run M4 ablation on the **26 held-out standalone answerable questions** (20 direct + 6 exact-term). Exclude refusal metrics from no-reranker runs.
* Evaluate the **6 held-out follow-ups** in M5 once the query rewriter is live (32 total held-out answerable questions).

**Metrics:** Recall@5, Recall@30, MRR@10, nDCG@10 (computed over the **full reranked list of 15** when reranking is on, not truncated at 5), p50 and p95 latency. For answers, hand-score 30 for faithfulness and citation correctness.

## 8. Success criteria (held-out set only)

* Recall@5 of at least **21/26** at M4 (standalone) and **26/32** at M5 (with follow-ups).
* Hybrid + reranker beats dense only on MRR@10, or the README explains why not.
* Refusal gating (reranker enabled): at least **8/10** unanswerable questions refused, and at most **1/32** false refusals on answerable questions.
* At least 90% of checked citations point to the right moment.
* p95 response under 10 s on your machine.
* Total spend: ₹0.

## 9. Milestones

| \# | Deliverable | Done when |
| --- | --- | --- |
| M1 | Ingest 5 videos | Transcripts spot-checked & BM25 tokenizer tested |
| M2 | Ingest all 30 videos | All 30 raw transcripts saved and checked |
| M3 | Golden set + dense-only baseline | 90 questions verified & first baseline numbers recorded |
| M4 | Hybrid + reranker + refusal gating | Ablation table filled on 26 held-out standalone questions |
| M5 | Conversation rewriter, answering, UI | Follow-ups evaluated (32 held-out answerable) & UI live |
| M6 | README, demo video | Results and failures documented |

## 10. Risks

* **Mixed Hindi-English speech or mixed scripts** may hurt transcription and BM25. Check in M1.
* **Downloading YouTube audio** may break or conflict with YouTube's terms. Ask the creator for permission; do not redistribute audio or transcripts.
* **Reranker too slow on CPU:** fall back to `mmarco-mMiniLMv2-L12-H384-v1` (or `ms-marco-MiniLM-L-6-v2` for English) or reduce candidate pool to top 10.
* **Free LLM limits change:** keep the provider swappable.

## 11. Open questions

| Question | Owner | Due |
| --- | --- | --- |
| Project deadline? | Adi | 3 Jan 2027 |
| RAM and GPU available? | Adi | 3 Jan 2027 |
| Lecture language and caption quality? | Adi | 7 Jan 2027 |
| Creator's permission and repo licence? | Adi | 7 Jan 2027 |