from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Principal:
    """The authenticated caller. Built only from a verified API key, never from request content."""

    team: str
    key_id: str  # human label of the key, not the key itself


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    team: str
    date: str
    version: str
    status: str
    is_current: bool
    section_id: str
    section: str  # heading path, e.g. "Employee Handbook 2026 > 3. Employment Basics > 3.6 Notice Periods"
    heading: str
    part: int
    text: str
    source_file: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


@dataclass
class Citation:
    doc_id: str
    title: str
    version: str
    date: str
    section_id: str
    section: str
    status: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_chunk(cls, c: Chunk) -> "Citation":
        return cls(c.doc_id, c.title, c.version, c.date, c.section_id, c.section, c.status)


@dataclass
class Hit:
    chunk: Chunk
    score: float  # cross-encoder score (higher is better)
    dense_rank: int | None = None
    lexical_rank: int | None = None
    fused_score: float = 0.0
    extra: dict = field(default_factory=dict)


_NUMBERED_SECTION = re.compile(r"^\d+(\.\d+)*$")


def source_label(c: Chunk, versioned_docs: frozenset[str] = frozenset()) -> str:
    """Citation text in the form used by the answer key, e.g. "Leave Policy v2, Annual Leave" or
    "Employee Handbook 2026, 5. Remote and Hybrid Working, 5.3". The version is shown only for documents that
    exist in more than one version, so the reader can tell which policy an answer comes from."""
    name = c.title
    if c.doc_id in versioned_docs:
        version = c.version[:-2] if c.version.endswith(".0") else c.version
        name = f"{name} v{version}"
    if _NUMBERED_SECTION.match(c.section_id):
        parts = c.section.split(" > ")
        if len(parts) >= 3:
            return f"{name}, {parts[1]}, {c.section_id}"
        return f"{name}, {c.section_id}"
    return f"{name}, {c.heading}"
