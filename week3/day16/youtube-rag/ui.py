"""Streamlit chat UI (PRD requirement 10): clickable timestamp links.

Redesigned with unslop principles: quiet graphite chrome, precise technical
character, one moment — the timestamp citation chip — carrying the detail.
"""

from __future__ import annotations

import json
import os
import uuid

import streamlit as st
from dotenv import load_dotenv

from answer import Answerer, RefusalGate
from chunk import chunk_transcript
from config import TRANSCRIPTS_DIR, ensure_dirs
from embed import Embedder
from ingest import Transcript, Segment, ingest_playlist
from rerank import Reranker
from retrieve import retrieve
from rewrite import QueryRewriter
from vectorstore import VectorStore

load_dotenv()

st.set_page_config(
    page_title="YouTube RAG — DSA Lecture Search",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS: quiet graphite chrome, one accent ---
st.markdown(
    """
<style>
/* Hide Streamlit chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Page */
.stApp {
    background-color: #141415;
    color: #ededed;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
        "Helvetica Neue", sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0f0f10;
    border-right: 1px solid rgba(237, 237, 237, 0.08);
    width: 260px;
}
section[data-testid="stSidebar"] h2 {
    color: #ededed;
    font-size: 14px;
    font-weight: 500;
    letter-spacing: 0.02em;
    margin: 0 0 16px 0;
    text-transform: uppercase;
}
section[data-testid="stSidebar"] .stNumberInput > div > div {
    background-color: #19191b;
    border: 1px solid rgba(237, 237, 237, 0.08);
    border-radius: 10px;
}
section[data-testid="stSidebar"] .stNumberInput input {
    color: #ededed;
    background-color: #19191b;
}
section[data-testid="stSidebar"] .stButton > button {
    background-color: transparent;
    border: 1px solid rgba(237, 237, 237, 0.08);
    color: #a1a1a6;
    width: 100%;
    text-align: left;
    padding: 10px 16px;
    border-radius: 10px;
    font-size: 13px;
    font-weight: 400;
    transition: border-color 150ms, color 150ms, background-color 150ms;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    border-color: #ededed;
    color: #ededed;
    background-color: #19191b;
}

/* Chat input */
.stChatInput > div > div {
    background-color: #19191b;
    border: 1px solid rgba(237, 237, 237, 0.08);
    border-radius: 10px;
}

/* Chat messages */
.stChatMessage {
    padding: 0;
    margin-bottom: 20px;
}
.stChatMessage [data-testid="stChatMessageContent"] {
    background-color: #19191b;
    border: 1px solid rgba(237, 237, 237, 0.08);
    border-radius: 12px;
    padding: 16px 20px;
}

/* Page heading */
.page-head {
    margin-bottom: 32px;
}
.page-head h1 {
    color: #ededed;
    font-size: 28px;
    font-weight: 400;
    margin: 0 0 4px 0;
    letter-spacing: -0.02em;
}
.page-head p {
    color: #85858b;
    font-size: 13px;
    margin: 0;
}

/* Rewritten query hint */
.rewrite-hint {
    font-size: 12px;
    color: #85858b;
    margin: 4px 0 16px 0;
    font-style: normal;
}

/* Citation chips — inline flex row */
.citation-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 16px;
}
.citation-chip {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background-color: #232325;
    border: 1px solid rgba(237, 237, 237, 0.06);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 12px;
    color: #a1a1a6;
    text-decoration: none;
    transition: border-color 150ms, background-color 150ms;
}
.citation-chip:hover {
    border-color: #ededed;
    background-color: #2a2a2d;
}
.citation-chip .chip-time {
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, monospace;
    font-size: 11px;
    color: #ededed;
    background: #0f0f10;
    padding: 2px 6px;
    border-radius: 4px;
}

/* Empty state when not indexed */
.empty-state {
    text-align: center;
    padding: 64px 24px;
    color: #85858b;
}
.empty-state h2 {
    color: #ededed;
    font-size: 20px;
    font-weight: 400;
    margin: 0 0 8px 0;
}
.empty-state p {
    margin: 0;
}

/* Status dot */
.index-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 8px;
}
.index-dot.ready { background-color: #4cc38a; }
.index-dot.empty { background-color: #85858b; }

/* Sidebar section label */
.sidebar-label {
    font-size: 11px;
    color: #85858b;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 24px 0 8px 0;
    display: block;
}
</style>
""",
    unsafe_allow_html=True,
)

ensure_dirs()

# --- Session state (singletons) ---
if "gate" not in st.session_state:
    st.session_state.gate = RefusalGate()
if "reranker" not in st.session_state:
    st.session_state.reranker = Reranker.with_fallback()
if "embedder" not in st.session_state:
    st.session_state.embedder = Embedder()
if "rewriter" not in st.session_state:
    st.session_state.rewriter = QueryRewriter()
if "answerer" not in st.session_state:
    st.session_state.answerer = Answerer(st.session_state.gate)
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed" not in st.session_state:
    st.session_state.indexed = False

# --- Sidebar: ingestion & indexing ---
with st.sidebar:
    st.markdown('<span class="sidebar-label">Indexing</span>', unsafe_allow_html=True)
    n_videos = st.number_input("Videos to ingest", min_value=1, max_value=128, value=5, step=1, label_visibility="collapsed")
    if st.button("Ingest videos", use_container_width=True):
        with st.spinner("Ingesting…"):
            transcripts = ingest_playlist(int(n_videos))
        st.success(f"Ingested {len(transcripts)} videos")
    if st.button("Build vector index", use_container_width=True):
        with st.spinner("Embedding & indexing…"):
            transcripts = []
            for fn in sorted(os.listdir(TRANSCRIPTS_DIR)):
                if fn.endswith(".json"):
                    with open(os.path.join(TRANSCRIPTS_DIR, fn), encoding="utf-8") as f:
                        raw = json.load(f)
                    transcripts.append(Transcript(
                        video_id=raw["video_id"], title=raw["title"],
                        segments=[Segment(**s) for s in raw["segments"]],
                        source=raw["source"]))
            embedder = st.session_state.embedder
            vs = VectorStore(dense_dim=embedder.dim)
            ids, dense, sparse, payloads = [], [], [], []
            for t in transcripts:
                for c in chunk_transcript(t):
                    ids.append(str(uuid.uuid5(uuid.NAMESPACE_URL, f"{t.video_id}-{c.start}")))
                    dense.append(embedder.encode_passages([c.text])[0])
                    sparse.append(vs.encode_sparse(c.text))
                    payloads.append({"video_id": t.video_id, "title": t.title,
                                     "start": c.start, "end": c.end, "text": c.text})
            vs.upsert(ids, dense, sparse, payloads)
        st.session_state.indexed = True
        st.success(f"Indexed {len(ids)} chunks")

# --- Main: page heading ---
st.markdown(
    """
    <div class="page-head">
        <h1>YouTube RAG</h1>
        <p>DSA lecture search — ask a concept question, get an answer with a link to the exact moment.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Chat history ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            chips = []
            for cit in msg["citations"]:
                url = (f"https://www.youtube.com/watch?v={cit['video_id']}"
                       f"&t={int(cit['start'])}s")
                chips.append(
                    f'<a href="{url}" class="citation-chip" target="_blank">'
                    f'<span class="chip-time">{int(cit["start"])}s</span>'
                    f'{cit["title"][:40]}…'
                    f'</a>'
                )
            st.markdown(
                f'<div class="citation-row">{"".join(chips)}</div>',
                unsafe_allow_html=True,
            )

# --- Chat input ---
if prompt := st.chat_input("Ask a DSA concept question…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Follow-up rewriting using recent turns (PRD requirement 8)
    standalone = st.session_state.rewriter.rewrite(
        prompt, st.session_state.messages[:-1])
    if standalone != prompt:
        st.markdown(
            f'<div class="rewrite-hint">Rewrote as: {standalone}</div>',
            unsafe_allow_html=True,
        )

    with st.chat_message("assistant"):
        if not st.session_state.indexed:
            st.markdown(
                """
                <div class="empty-state">
                    <h2>No vector index yet</h2>
                    <p>Ingest and index some videos before asking.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            answer_text = "Please ingest and index some videos before asking."
            citations = []
            refused = True
        else:
            with st.spinner("Retrieving…"):
                q_dense = st.session_state.embedder.encode_queries([standalone])[0]
                vs = VectorStore(dense_dim=st.session_state.embedder.dim)
                sparse_query = vs.encode_sparse(standalone)
                hits = retrieve(vs, q_dense, sparse_query)
                ranked = st.session_state.reranker.rerank(standalone, hits)
                answer = st.session_state.answerer.answer(
                    standalone, ranked, st.session_state.reranker.model_name)
            answer_text = answer.text
            citations = answer.citations
            refused = answer.refused
        if refused:
            st.warning(answer_text)
        else:
            st.markdown(answer_text)
            if citations:
                chips = []
                for cit in citations:
                    url = (f"https://www.youtube.com/watch?v={cit['video_id']}"
                           f"&t={int(cit['start'])}s")
                    chips.append(
                        f'<a href="{url}" class="citation-chip" target="_blank">'
                        f'<span class="chip-time">{int(cit["start"])}s</span>'
                        f'{cit["title"][:40]}…'
                        f'</a>'
                    )
                st.markdown(
                    f'<div class="citation-row">{"".join(chips)}</div>',
                    unsafe_allow_html=True,
                )
    st.session_state.messages.append({
        "role": "assistant", "content": answer_text or "(refused)",
        "citations": citations,
    })
