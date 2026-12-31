"""Configuration for the YouTube RAG project.

All secrets come from the repo-root `.env` file (GROQ_API_KEY, QDRANT_URL,
QDRANT_API_KEY). Nothing here is hard-coded that shouldn't be.
"""

import os
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
load_dotenv(os.path.join(ROOT, ".env"))
print("Loaded environment variables:")
print(f"QDRANT_URL: {os.getenv('QDRANT_URL', 'NOT FOUND')}")
print(f"QDRANT_API_KEY: {os.getenv('QDRANT_API_KEY', 'NOT FOUND')}")
print(f"GROQ_API_KEY: {os.getenv('GROQ_API_KEY', 'NOT FOUND')}")

# --- Corpus (PRD section 3) ---
PLAYLIST_URL = "https://www.youtube.com/playlist?list=PLbJhGqY-mq47k_WLUtzVjmarUm1EuXPj2"
VIDEOS_V1 = 30
MIN_TOPICS_V1 = 4

# --- Chunking (PRD requirement 2) ---
# Baseline interpretation: 75 s windows, 15 s overlap (60 s hop), first
# window starts at 75 s. Same as prior art; revisit if M1 recall is weak.
CHUNK_START_SEC = 75
CHUNK_LEN_SEC = 75
CHUNK_OVERLAP_SEC = 15

# --- Embeddings (PRD requirement 3) ---
DENSE_MODEL = "intfloat/multilingual-e5-small"
DENSE_COMPARE_MODEL = "BAAI/bge-m3"
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# --- Retrieval (PRD requirement 5) ---
DENSE_TOP = 30
SPARSE_TOP = 30

# --- Reranking (PRD requirement 6) ---
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_FALLBACK_MULTILINGUAL = "mmarco-mMiniLMv2-L12-H384-v1"
RERANKER_FALLBACK_ENGLISH = "ms-marco-MiniLM-L-6-v2"
RERANK_FUSE_TOP = 15      # fused candidates scored by the reranker
RERANK_SEND_TO_LLM = 5    # top chunks actually sent to the LLM

# --- Qdrant (cloud, per project decision; creds from .env) ---
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = "youtube_rag_dsa"

# --- Groq (PRD requirement 7) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# --- Paths ---
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TRANSCRIPTS_DIR = os.path.join(DATA_DIR, "transcripts")
GOLDEN_SET_PATH = os.path.join(DATA_DIR, "golden_set.json")
RESULTS_PATH = os.path.join(DATA_DIR, "results.json")

def ensure_dirs() -> None:
    os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
