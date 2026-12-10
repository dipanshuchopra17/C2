"""Authentication and the single access-control rule.

The caller's team comes only from the API key. Nothing in a question, tool argument or document can
change it.

SKA_API_KEYS (or the file named by SKA_API_KEYS_FILE, one entry per line) holds comma-separated entries
``team:label:secret`` where ``secret`` is either the key itself or ``sha256=<hex digest of the key>``.
Keys are hashed in memory and compared in constant time.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass

from .models import Chunk, Principal

PUBLIC_TEAM = "all"


def can_view(team: str, doc_team: str) -> bool:
    """The one access rule: a document is visible to its own team and to everyone if its team is 'all'."""
    return doc_team == PUBLIC_TEAM or (bool(team) and doc_team == team)


def chunk_visible(principal: Principal, chunk: Chunk) -> bool:
    return can_view(principal.team, chunk.team)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _Entry:
    digest: str
    team: str
    label: str


class AuthStore:
    def __init__(self, entries: list[_Entry], raw_keys: list[str] | None = None):
        self._entries = entries
        # Raw keys are kept only so the audit logger can scrub them from logged text.
        self._raw_keys = [k for k in (raw_keys or []) if k]

    @classmethod
    def from_env(cls, value: str | None = None) -> "AuthStore":
        if value is None:
            value = os.environ.get("SKA_API_KEYS", "")
            key_file = os.environ.get("SKA_API_KEYS_FILE")
            if key_file and os.path.exists(key_file):
                with open(key_file, encoding="utf-8") as f:
                    value = f"{value},{f.read()}"
        entries: list[_Entry] = []
        raw: list[str] = []
        for item in filter(None, (p.strip() for p in value.replace("\n", ",").split(","))):
            parts = item.split(":", 2)
            if len(parts) != 3 or not all(parts):
                raise ValueError("SKA_API_KEYS entries must look like team:label:key")
            team, label, secret = parts
            if secret.startswith("sha256="):
                digest = secret.removeprefix("sha256=").lower()
            else:
                digest = hash_key(secret)
                raw.append(secret)
            entries.append(_Entry(digest, team.strip().lower(), label.strip()))
        return cls(entries, raw)

    def authenticate(self, key: str | None) -> Principal | None:
        if not key:
            return None
        digest = hash_key(key.strip())
        match: _Entry | None = None
        for entry in self._entries:  # no early exit: constant work per attempt
            if hmac.compare_digest(digest, entry.digest):
                match = entry
        return Principal(team=match.team, key_id=match.label) if match else None

    @property
    def secrets_to_scrub(self) -> list[str]:
        return list(self._raw_keys)

    def __bool__(self) -> bool:
        return bool(self._entries)


def extract_key(x_api_key: str | None, authorization: str | None) -> str | None:
    if x_api_key:
        return x_api_key
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None
