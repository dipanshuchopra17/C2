"""Deterministic relevance gate shared by the agent and the MCP search tool.

This is what makes "I don't know" a property of the code rather than of a prompt: if the best passage
scores below the cut-off, or the passages do not contain the question's key terms, nothing is returned.
"""

from __future__ import annotations

from .config import Settings
from .models import Hit
from .textutil import content_terms


def is_relevant(settings: Settings, query: str, hits: list[Hit]) -> bool:
    if not hits or hits[0].score < settings.min_rerank_score:
        return False
    terms = set(content_terms(query))
    if not terms:
        return False
    haystack = set(content_terms(" ".join(f"{h.chunk.section} {h.chunk.text}" for h in hits)))
    return len(terms & haystack) / len(terms) >= settings.min_coverage
