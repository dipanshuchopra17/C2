"""Wires settings, index, auth, audit log and agent together for the API and the MCP server."""

from __future__ import annotations

from dataclasses import dataclass

from .access import AuthStore
from .assistant import Agent
from .assistant.llm import AnthropicLLM
from .audit import AuditLog
from .config import Settings, get_settings
from .ingest import ensure_index
from .retriever import KnowledgeBase


@dataclass
class Services:
    settings: Settings
    kb: KnowledgeBase
    auth: AuthStore
    audit: AuditLog
    agent: Agent


def build_services(settings: Settings | None = None, auth: AuthStore | None = None, llm=None) -> Services:
    settings = settings or get_settings()
    ensure_index(settings)
    kb = KnowledgeBase.load(settings)
    auth = auth if auth is not None else AuthStore.from_env()
    if llm is None and settings.anthropic_api_key:
        llm = AnthropicLLM(settings.anthropic_api_key, settings.llm_model)
    audit = AuditLog(settings.audit_log, lambda: auth.secrets_to_scrub)
    return Services(settings, kb, auth, audit, Agent(kb, settings, llm))
