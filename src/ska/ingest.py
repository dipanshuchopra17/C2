"""Ingestion: parse documents, split by section, attach metadata, embed, write the index."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import Settings
from .embeddings import Embedder
from .models import Chunk
from .sanitize import strip_injections

log = logging.getLogger("ska.ingest")

REQUIRED_FIELDS = ("doc_id", "title", "team", "date", "version")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
NUMBERED_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s")


@dataclass
class ParsedDoc:
    meta: dict
    body: str
    source_file: str


@dataclass
class IngestReport:
    documents: int = 0
    chunks: int = 0
    skipped: list[dict] = field(default_factory=list)
    quarantined: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "documents": self.documents,
            "chunks": self.chunks,
            "skipped": self.skipped,
            "quarantined": self.quarantined,
        }


def parse_front_matter(raw: str) -> tuple[dict, str]:
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    meta: dict[str, str] = {}
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            return meta, "\n".join(lines[i + 1 :])
        if ":" in lines[i]:
            key, _, value = lines[i].partition(":")
            meta[key.strip().lower()] = value.strip()
    return {}, raw


def version_key(version: str) -> tuple:
    return tuple(int(p) if p.isdigit() else 0 for p in re.split(r"[.\-]", version))


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def split_sections(body: str) -> list[tuple[list[str], str, str]]:
    """Return (heading_path_without_title, heading, text) for each section that has body text."""
    sections: list[tuple[list[str], str, str]] = []
    stack: list[tuple[int, str]] = []
    heading = ""
    buf: list[str] = []

    def flush():
        text = "\n".join(buf).strip()
        if text and heading:
            path = [h for lvl, h in stack if lvl >= 2]
            sections.append((path, heading, text))

    for line in body.splitlines():
        m = HEADING_RE.match(line)
        if m:
            flush()
            buf = []
            level, heading = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            buf.append(line)
    flush()
    return sections


def split_paragraphs(text: str, max_words: int) -> list[str]:
    """Pack paragraphs into parts of at most max_words. Tables and lists stay in one paragraph."""
    parts: list[str] = []
    current: list[str] = []
    count = 0
    for para in re.split(r"\n\s*\n", text):
        words = len(para.split())
        if current and count + words > max_words:
            parts.append("\n\n".join(current))
            current, count = [], 0
        current.append(para)
        count += words
    if current:
        parts.append("\n\n".join(current))
    return parts


def load_documents(docs_dir: Path, report: IngestReport) -> list[ParsedDoc]:
    docs: list[ParsedDoc] = []
    for path in sorted(docs_dir.glob("*.md")):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        missing = [f for f in REQUIRED_FIELDS if not meta.get(f)]
        if missing:
            # Fail closed: a document without a team label is never indexed.
            report.skipped.append({"file": path.name, "reason": f"missing front matter: {', '.join(missing)}"})
            continue
        meta["team"] = meta["team"].strip().lower()
        meta.setdefault("status", "current")
        docs.append(ParsedDoc(meta, body, path.name))
    return docs


def build_chunks(docs: list[ParsedDoc], max_words: int, report: IngestReport) -> list[Chunk]:
    latest: dict[str, tuple] = {}
    for d in docs:
        key = version_key(d.meta["version"])
        if d.meta["doc_id"] not in latest or key > latest[d.meta["doc_id"]]:
            latest[d.meta["doc_id"]] = key

    chunks: list[Chunk] = []
    for d in docs:
        m = d.meta
        is_current = (
            version_key(m["version"]) == latest[m["doc_id"]] and not m["status"].lower().startswith("superseded")
        )
        used_ids: set[str] = set()
        for path, heading, text in split_sections(d.body):
            clean, removed = strip_injections(text)
            for para in removed:
                report.quarantined.append(
                    {"file": d.source_file, "section": heading, "reason": "instruction-like text", "snippet": para[:80]}
                )
            if not clean:
                continue
            num = NUMBERED_RE.match(heading)
            section_id = num.group(1) if num else slugify(heading)
            if section_id in used_ids:
                n = 2
                while f"{section_id}-{n}" in used_ids:
                    n += 1
                section_id = f"{section_id}-{n}"
            used_ids.add(section_id)
            full_path = " > ".join([m["title"], *path])
            pieces = split_paragraphs(clean, max_words)
            for i, piece in enumerate(pieces):
                suffix = f"/{i + 1}" if len(pieces) > 1 else ""
                chunks.append(
                    Chunk(
                        chunk_id=f"{m['doc_id']}@{m['version']}#{section_id}{suffix}",
                        doc_id=m["doc_id"],
                        title=m["title"],
                        team=m["team"],
                        date=m["date"],
                        version=m["version"],
                        status=m["status"],
                        is_current=is_current,
                        section_id=section_id,
                        section=full_path,
                        heading=heading,
                        part=i + 1,
                        text=piece,
                        source_file=d.source_file,
                    )
                )
    return chunks


def embedding_text(c: Chunk) -> str:
    return f"{c.section}\n{c.text}"


def docs_fingerprint(docs_dir: Path, settings: Settings) -> str:
    h = hashlib.sha256()
    h.update(f"{settings.embedding_model}|{settings.max_chunk_words}".encode())
    for path in sorted(docs_dir.glob("*.md")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def build_index(settings: Settings) -> dict:
    report = IngestReport()
    docs = load_documents(settings.docs_dir, report)
    chunks = build_chunks(docs, settings.max_chunk_words, report)
    report.documents = len(docs)
    report.chunks = len(chunks)

    embedder = Embedder(settings.embedding_model)
    matrix = embedder.embed_passages([embedding_text(c) for c in chunks])

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    (settings.index_dir / "chunks.json").write_text(
        json.dumps([c.to_dict() for c in chunks], indent=1), encoding="utf-8"
    )
    np.save(settings.index_dir / "embeddings.npy", matrix)
    manifest = {
        "fingerprint": docs_fingerprint(settings.docs_dir, settings),
        "embedding_model": settings.embedding_model,
        "report": report.to_dict(),
    }
    (settings.index_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log.info("indexed %d documents into %d chunks", report.documents, report.chunks)
    return manifest


def ensure_index(settings: Settings, force: bool = False) -> dict:
    manifest_path = settings.index_dir / "manifest.json"
    if not force and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("fingerprint") == docs_fingerprint(settings.docs_dir, settings):
            return manifest
    return build_index(settings)
