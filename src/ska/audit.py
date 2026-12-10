"""Audit log: one JSON line per call with time, team, tool, query and outcome.

Never written: raw API keys, answers, or document text. Queries are scrubbed of known keys and of
anything that looks like a credential before they are stored.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

MAX_QUERY_CHARS = 500
_CREDENTIAL_RE = re.compile(
    r"(?i)\bbearer\s+\S+|\bsk-[A-Za-z0-9_\-]{8,}|\b[A-Za-z0-9_\-]{32,}\b|(?:api[_-]?key|token|password|secret)\s*[:=]\s*\S+"
)

OUTCOMES = ("answered", "not_found", "chitchat", "found", "auth_failed", "invalid_request", "error")


def scrub(text: str, secrets: list[str]) -> str:
    for s in sorted(secrets, key=len, reverse=True):
        if s:
            text = text.replace(s, "[REDACTED]")
    text = _CREDENTIAL_RE.sub("[REDACTED]", text)
    return text[:MAX_QUERY_CHARS]


class AuditLog:
    def __init__(self, path: Path, secrets_provider: Callable[[], list[str]] = lambda: []):
        self.path = Path(path)
        self._secrets = secrets_provider
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        team: str,
        tool: str,
        query: str,
        outcome: str,
        key_id: str | None = None,
        request_id: str | None = None,
        detail: dict | None = None,
    ) -> dict:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "team": team,
            "key_id": key_id,
            "tool": tool,
            "query": scrub(query or "", self._secrets()),
            "outcome": outcome,
            "request_id": request_id,
        }
        if detail:
            entry["detail"] = detail
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return entry
