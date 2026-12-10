"""Access-controlled hybrid retrieval: dense + BM25, reciprocal rank fusion, cross-encoder rerank.

Security property: the set of chunks a caller may see is computed first, from the caller's team. Dense
scoring, BM25 statistics (document frequencies, average length) and reranking only ever touch that set, so
documents outside it cannot influence which results come back or how they score. A restricted document
therefore behaves exactly like a document that does not exist.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .access import chunk_visible
from .config import Settings
from .embeddings import Embedder, Reranker
from .models import Chunk, Hit, Principal
from .textutil import tokenize

RRF_K = 60
MODES = ("dense", "bm25", "hybrid", "hybrid+rerank")


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf), dtype=np.float32)
        for t in set(query_tokens):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    norm = 1 - self.b + self.b * self.len[i] / (self.avg or 1.0)
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * norm)
        return out


@dataclass
class _View:
    """Everything a given team may search, with its own lexical statistics."""

    indices: np.ndarray
    bm25: BM25


class KnowledgeBase:
    def __init__(self, settings: Settings, chunks: list[Chunk], matrix: np.ndarray):
        self.settings = settings
        self.chunks = chunks
        self.matrix = matrix
        self.embedder = Embedder(settings.embedding_model)
        self.reranker = Reranker(settings.reranker_model)
        self._view = lru_cache(maxsize=64)(self._build_view)

    @classmethod
    def load(cls, settings: Settings) -> "KnowledgeBase":
        index_dir = Path(settings.index_dir)
        chunks = [Chunk.from_dict(d) for d in json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))]
        matrix = np.load(index_dir / "embeddings.npy")
        return cls(settings, chunks, matrix)

    def _build_view(self, team: str, include_superseded: bool) -> _View:
        probe = Principal(team=team, key_id="")
        idx = [
            i
            for i, c in enumerate(self.chunks)
            if chunk_visible(probe, c) and (include_superseded or c.is_current)
        ]
        bm25 = BM25([tokenize(f"{self.chunks[i].section} {self.chunks[i].text}") for i in idx])
        return _View(np.array(idx, dtype=np.int64), bm25)

    def search(
        self,
        principal: Principal,
        query: str,
        top_k: int | None = None,
        include_superseded: bool = False,
        mode: str = "hybrid+rerank",
    ) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}")
        top_k = top_k or self.settings.top_k
        query = query.strip()
        view = self._view(principal.team, include_superseded)
        if not query or len(view.indices) == 0:
            return []

        n_cand = self.settings.candidates
        dense_scores = self.matrix[view.indices] @ self.embedder.embed_query(query)
        lex_scores = view.bm25.scores(tokenize(query))

        dense_order = np.argsort(-dense_scores)[:n_cand]
        lex_order = [i for i in np.argsort(-lex_scores)[:n_cand] if lex_scores[i] > 0]
        dense_rank = {int(i): r for r, i in enumerate(dense_order, 1)}
        lex_rank = {int(i): r for r, i in enumerate(lex_order, 1)}

        if mode == "dense":
            fused = {int(i): float(dense_scores[i]) for i in dense_order}
        elif mode == "bm25":
            fused = {int(i): float(lex_scores[i]) for i in lex_order}
        else:
            fused = {}
            for ranks in (dense_rank, lex_rank):
                for i, r in ranks.items():
                    fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)

        ordered = sorted(fused, key=lambda i: -fused[i])[: max(n_cand, top_k)]
        hits = [
            Hit(
                chunk=self.chunks[int(view.indices[i])],
                score=fused[i],
                dense_rank=dense_rank.get(i),
                lexical_rank=lex_rank.get(i),
                fused_score=fused[i],
            )
            for i in ordered
        ]
        if mode == "hybrid+rerank" and hits:
            scores = self.reranker.score(query, [f"{h.chunk.section}\n{h.chunk.text}" for h in hits])
            for h, s in zip(hits, scores):
                h.score = s
            hits.sort(key=lambda h: -h.score)
        return hits[:top_k]

    def get_section(
        self, principal: Principal, doc_id: str, section_id: str, version: str | None = None
    ) -> dict | None:
        """Full text of one section, or None. None covers 'missing' and 'not allowed' alike."""
        parts = [
            c
            for c in self.chunks
            if c.doc_id == doc_id
            and c.section_id == section_id
            and chunk_visible(principal, c)
            and ((c.version == version) if version else c.is_current)
        ]
        if not parts:
            return None
        parts.sort(key=lambda c: c.part)
        first = parts[0]
        return {
            "doc_id": first.doc_id,
            "title": first.title,
            "version": first.version,
            "date": first.date,
            "status": first.status,
            "section_id": first.section_id,
            "section": first.section,
            "text": "\n\n".join(c.text for c in parts),
        }

    def list_sources(self, principal: Principal, include_superseded: bool = False) -> list[dict]:
        docs: dict[tuple[str, str], dict] = {}
        for c in self.chunks:
            if not chunk_visible(principal, c) or not (include_superseded or c.is_current):
                continue
            key = (c.doc_id, c.version)
            doc = docs.setdefault(
                key,
                {
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "version": c.version,
                    "date": c.date,
                    "status": c.status,
                    "sections": [],
                },
            )
            if not any(s["section_id"] == c.section_id for s in doc["sections"]):
                doc["sections"].append({"section_id": c.section_id, "heading": c.heading})
        return sorted(docs.values(), key=lambda d: (d["doc_id"], d["version"]))
