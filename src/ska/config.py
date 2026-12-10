"""Runtime configuration, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

NOT_FOUND_MESSAGE = "I don't know. I couldn't find an answer to that in the documents available to you."


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    docs_dir: Path = field(default_factory=lambda: Path(os.environ.get("SKA_DOCS_DIR", "data/docs")))
    index_dir: Path = field(default_factory=lambda: Path(os.environ.get("SKA_INDEX_DIR", "data/index")))
    audit_log: Path = field(default_factory=lambda: Path(os.environ.get("SKA_AUDIT_LOG", "data/logs/audit.jsonl")))

    embedding_model: str = field(default_factory=lambda: os.environ.get("SKA_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    reranker_model: str = field(
        default_factory=lambda: os.environ.get("SKA_RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    )

    max_chunk_words: int = field(default_factory=lambda: _env_int("SKA_MAX_CHUNK_WORDS", 300))
    candidates: int = field(default_factory=lambda: _env_int("SKA_CANDIDATES", 20))
    top_k: int = field(default_factory=lambda: _env_int("SKA_TOP_K", 4))

    # Cross-encoder logit below which the best passage is treated as irrelevant.
    min_rerank_score: float = field(default_factory=lambda: _env_float("SKA_MIN_RERANK_SCORE", 0.0))
    # Share of the question's content words that must appear in the retrieved passages.
    min_coverage: float = field(default_factory=lambda: _env_float("SKA_MIN_COVERAGE", 0.5))

    # LLM is optional. Without ANTHROPIC_API_KEY the agent uses deterministic rules and extractive answers.
    llm_model: str = field(default_factory=lambda: os.environ.get("SKA_LLM_MODEL", "claude-sonnet-4-5"))
    anthropic_api_key: str | None = field(default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY") or None)


def get_settings() -> Settings:
    return Settings()
