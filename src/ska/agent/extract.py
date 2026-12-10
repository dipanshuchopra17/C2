"""Extractive evidence selection used when no LLM is configured."""

from __future__ import annotations

import re

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


def _clean(s: str) -> str:
    return re.sub(r"\*\*|__|`", "", s).strip()


def _cells(row: str) -> list[str]:
    return [_clean(c) for c in row.strip().strip("|").split("|")]


def split_units(text: str) -> list[str]:
    """Split a section into sentences, list items and labelled table rows."""
    units: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            header = _cells(block[0])
            for row in block[1:]:
                if set(row.replace("|", "").replace(" ", "")) <= set("-:"):
                    continue
                values = _cells(row)
                units.append("; ".join(f"{h}: {v}" for h, v in zip(header, values)))
            continue
        if line:
            for sent in _SENTENCE_SPLIT.split(_clean(line)):
                if sent.strip():
                    units.append(sent.strip())
        i += 1
    return units
