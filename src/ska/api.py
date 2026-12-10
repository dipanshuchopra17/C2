"""REST API for company apps: POST /ask with API-key authentication."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .access import extract_key
from .service import Services, build_services

log = logging.getLogger("ska.api")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class CitationOut(BaseModel):
    doc_id: str
    title: str
    version: str
    date: str
    section_id: str
    section: str
    status: str


class AskResponse(BaseModel):
    answer: str
    outcome: str = Field(description="answered | not_found | chitchat")
    citations: list[CitationOut]
    request_id: str


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or build_services()
        yield

    app = FastAPI(title="Secure Knowledge Assistant", version="1.0.0", lifespan=lifespan)
    if services is not None:
        app.state.services = services

    def svc() -> Services:
        return app.state.services

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # The body is not logged: it failed validation and may not be a question at all.
        svc().audit.record(team="unknown", tool="ask", query="", outcome="invalid_request")
        return JSONResponse(status_code=422, content={"detail": "Invalid request: send {\"question\": \"...\"}"})

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask(
        body: AskRequest,
        request: Request,
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ):
        s = svc()
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        principal = s.auth.authenticate(extract_key(x_api_key, authorization))
        if principal is None:
            s.audit.record(team="unknown", tool="ask", query=body.question, outcome="auth_failed", request_id=request_id)
            raise HTTPException(status_code=401, detail="Invalid or missing API key", headers={"WWW-Authenticate": "ApiKey"})
        try:
            result = s.agent.ask(principal, body.question)
        except Exception:
            log.exception("ask failed")
            s.audit.record(
                team=principal.team, key_id=principal.key_id, tool="ask", query=body.question, outcome="error", request_id=request_id
            )
            raise HTTPException(status_code=500, detail="Internal error") from None
        s.audit.record(
            team=principal.team,
            key_id=principal.key_id,
            tool="ask",
            query=body.question,
            outcome=result.outcome,
            request_id=request_id,
            detail={"route": result.route, "cited": [c["doc_id"] for c in result.citations]},
        )
        return AskResponse(answer=result.answer, outcome=result.outcome, citations=result.citations, request_id=request_id)

    return app


def app_factory() -> FastAPI:
    return create_app()
