"""Embeddings (PRD requirement 3).

multilingual-e5-small locally, compared against bge-m3. Prefix `query: ` on
queries and `passage: ` on chunks before encoding, exactly as e5 requires.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer

from config import DENSE_COMPARE_MODEL, DENSE_MODEL, PASSAGE_PREFIX, QUERY_PREFIX


@lru_cache(maxsize=4)
def _model(name: str) -> SentenceTransformer:
    return SentenceTransformer(name)


class Embedder:
    def __init__(self, model_name: str = DENSE_MODEL) -> None:
        self.model_name = model_name
        self.model = _model(model_name)
        try:
            self.dim = int(self.model.get_embedding_dimension())
        except AttributeError:
            self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode_passages(self, texts: Iterable[str]) -> np.ndarray:
        prefixed = [PASSAGE_PREFIX + t for t in texts]
        return np.asarray(self.model.encode(prefixed, normalize_embeddings=True),
                          dtype="float32")

    def encode_queries(self, texts: Iterable[str]) -> np.ndarray:
        prefixed = [QUERY_PREFIX + t for t in texts]
        return np.asarray(self.model.encode(prefixed, normalize_embeddings=True),
                          dtype="float32")
