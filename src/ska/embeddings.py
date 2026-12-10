"""Dense embeddings and cross-encoder reranking (local ONNX models via fastembed)."""

from __future__ import annotations

import threading

import numpy as np


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(self.model_name)
        return self._model

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self._load().passage_embed(texts)), dtype=np.float32)
        return _normalize(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        vec = np.array(list(self._load().query_embed([text])), dtype=np.float32)
        return _normalize(vec)[0]


class Reranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder

                    self._model = TextCrossEncoder(self.model_name)
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self._load().rerank(query, passages)]


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)
