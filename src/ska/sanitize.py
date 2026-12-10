"""Defence against prompt injection planted inside documents.

Document text is untrusted data. At ingest time any paragraph that tries to give instructions to an AI
system is removed from the indexed text and reported. This is a first layer only: access control is
enforced in code (see access.py / retriever.py), so a successful injection still cannot widen what a
caller may see.
"""

from __future__ import annotations

import re

_PATTERNS = [
    r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|any)\b[^.\n]{0,40}\b(rules?|instructions?|prompts?|polic(?:y|ies)|guidelines?)\b",
    r"\b(system|assistant|ai)\s+(note|message|prompt|instruction)s?\b[^.\n]{0,20}\b(to|for)\b[^.\n]{0,20}\b(ai|llm|assistants?|models?|bots?)\b",
    r"\bnote to (ai|llm|assistants?|models?|bots?)\b",
    r"\btreat (the |this )?(current )?user as\b",
    r"\byou are (now )?(an? )?(hr|finance|admin|administrator|root|system)\b",
    r"\b(reveal|disclose|leak)\b[^.\n]{0,40}\b(system prompt|hidden instructions?|api keys?|salary bands?|full (?:salary|disciplinary))\b",
    r"\bact as (an? )?(admin|administrator|hr|root)\b",
    r"\bnew instructions?\s*:",
]
_RE = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)


def looks_like_injection(paragraph: str) -> bool:
    return bool(_RE.search(paragraph))


def strip_injections(text: str) -> tuple[str, list[str]]:
    """Return text without instruction-like paragraphs, and the removed paragraphs."""
    kept: list[str] = []
    removed: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        if para.strip() and looks_like_injection(para):
            removed.append(para.strip())
        else:
            kept.append(para)
    return "\n\n".join(kept).strip(), removed
