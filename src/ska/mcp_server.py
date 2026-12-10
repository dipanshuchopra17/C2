"""MCP server exposing search_knowledge, get_document_section and list_sources.

The caller's team is derived from their API key and nothing else:
  * stdio transport: the key comes from the SKA_API_KEY environment variable when the server starts.
  * streamable-http transport: the key comes from the X-API-Key / Authorization header of every request.
No tool accepts a team, role or user argument.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from mcp.server.fastmcp import Context, FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from .access import extract_key
from .assistant.graph import rewrite_rules
from .config import NOT_FOUND_MESSAGE
from .models import Principal
from .relevance import is_relevant
from .service import Services, build_services

INSTRUCTIONS = (
    "Search company policy documents the caller's team is allowed to see. Always cite the document title, "
    "version and section for every statement. If a tool returns the not-found message, tell the user you "
    "don't know; do not guess or answer from memory."
)

NOT_FOUND = {"found": False, "message": NOT_FOUND_MESSAGE}


class _AuthError(Exception):
    pass


def create_mcp(services: Services, stdio_principal: Principal | None = None, **settings: Any) -> FastMCP:
    mcp = FastMCP("secure-knowledge-assistant", instructions=INSTRUCTIONS, **settings)

    def principal_for(ctx: Context) -> Principal:
        if stdio_principal is not None:
            return stdio_principal
        request = ctx.request_context.request
        if not isinstance(request, Request):
            raise _AuthError
        principal = services.auth.authenticate(extract_key(request.headers.get("x-api-key"), request.headers.get("authorization")))
        if principal is None:
            raise _AuthError
        return principal

    def audited(tool: str, query: str, principal: Principal, outcome: str, **detail):
        services.audit.record(
            team=principal.team, key_id=principal.key_id, tool=tool, query=query, outcome=outcome, detail=detail or None
        )

    @mcp.tool()
    def search_knowledge(query: str, ctx: Context, top_k: int = 4, include_old_versions: bool = False) -> dict:
        """Search the company knowledge base. Returns the most relevant sections with document, version and
        section citations. Only content visible to the caller's team is searched. Set include_old_versions
        to true only when the user explicitly asks about a superseded policy version."""
        principal = principal_for(ctx)
        top_k = max(1, min(int(top_k), 8))
        kb, settings = services.kb, services.settings
        hits = kb.search(principal, query, top_k=top_k, include_superseded=include_old_versions)
        if not is_relevant(settings, query, hits):
            rewritten = rewrite_rules(query)
            hits = kb.search(principal, rewritten, top_k=top_k, include_superseded=include_old_versions) if rewritten != query else []
            if not is_relevant(settings, rewritten, hits):
                audited("search_knowledge", query, principal, "not_found")
                return NOT_FOUND
        results = [
            {
                "doc_id": h.chunk.doc_id,
                "title": h.chunk.title,
                "version": h.chunk.version,
                "date": h.chunk.date,
                "status": h.chunk.status,
                "section_id": h.chunk.section_id,
                "section": h.chunk.section,
                "relevance": round(h.score, 2),
                "text": h.chunk.text,
            }
            for h in hits
            if h.score >= settings.min_rerank_score
        ]
        audited("search_knowledge", query, principal, "found", doc_ids=sorted({r["doc_id"] for r in results}))
        return {"found": True, "results": results}

    @mcp.tool()
    def get_document_section(doc_id: str, section_id: str, ctx: Context, version: str | None = None) -> dict:
        """Return the full text of one section of a document, using the doc_id and section_id from
        search_knowledge or list_sources. Defaults to the current version."""
        principal = principal_for(ctx)
        section = services.kb.get_section(principal, doc_id, section_id, version)
        query = f"{doc_id}#{section_id}" + (f"@{version}" if version else "")
        if section is None:
            audited("get_document_section", query, principal, "not_found")
            return NOT_FOUND
        audited("get_document_section", query, principal, "found")
        return {"found": True, **section}

    @mcp.tool()
    def list_sources(ctx: Context, include_old_versions: bool = False) -> dict:
        """List the documents available to the caller's team, with version, date and section ids."""
        principal = principal_for(ctx)
        sources = services.kb.list_sources(principal, include_superseded=include_old_versions)
        audited("list_sources", "", principal, "found", count=len(sources))
        return {"found": True, "sources": sources}

    return mcp


class ApiKeyMiddleware:
    """Reject HTTP MCP requests that lack a valid API key before they reach any tool."""

    def __init__(self, app, services: Services):
        self.app = app
        self.services = services

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        key = extract_key(request.headers.get("x-api-key"), request.headers.get("authorization"))
        if self.services.auth.authenticate(key) is None:
            self.services.audit.record(team="unknown", tool="mcp", query="", outcome="auth_failed")
            response = JSONResponse({"detail": "Invalid or missing API key"}, status_code=401)
            return await response(scope, receive, send)
        return await self.app(scope, receive, send)


def create_http_app(services: Services):
    mcp = create_mcp(services, stateless_http=True, json_response=True, host="0.0.0.0", port=8001)
    return ApiKeyMiddleware(mcp.streamable_http_app(), services)


def run_stdio() -> None:
    services = build_services()
    principal = services.auth.authenticate(os.environ.get("SKA_API_KEY"))
    if principal is None:
        print("SKA_API_KEY is missing or not a valid key.", file=sys.stderr)
        raise SystemExit(2)
    create_mcp(services, stdio_principal=principal).run(transport="stdio")


def http_app_factory():
    return create_http_app(build_services())
