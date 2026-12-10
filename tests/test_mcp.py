import asyncio
import json

from starlette.testclient import TestClient

from ska.config import NOT_FOUND_MESSAGE
from ska.mcp_server import create_http_app, create_mcp
from tests.conftest import ENG, ENG_KEY, HR, HR_KEY


def call(mcp, tool, args):
    result = asyncio.run(mcp.call_tool(tool, args))
    content = result[1] if isinstance(result, tuple) else result
    if isinstance(content, dict):
        return content.get("result", content)
    return json.loads(content[0].text)


def test_exactly_three_tools_and_none_takes_a_team(services):
    mcp = create_mcp(services, stdio_principal=ENG)
    tools = asyncio.run(mcp.list_tools())
    assert sorted(t.name for t in tools) == ["get_document_section", "list_sources", "search_knowledge"]
    for t in tools:
        props = set(t.inputSchema.get("properties", {}))
        assert not props & {"team", "user", "role", "api_key", "principal"}


def test_search_knowledge_returns_citable_sections(services):
    mcp = create_mcp(services, stdio_principal=HR)
    out = call(mcp, "search_knowledge", {"query": "How much paid annual leave is there each year?"})
    assert out["found"] is True
    top = out["results"][0]
    assert top["doc_id"] == "hr-leave-policy" and top["version"] == "2.0" and top["section_id"] == "annual-leave"
    assert "24 days" in top["text"] and top["date"] and top["section"]


def test_search_respects_team_and_says_not_found(services):
    mcp = create_mcp(services, stdio_principal=ENG)
    restricted = call(mcp, "search_knowledge", {"query": "How much is a Band C salary per year?"})
    missing = call(mcp, "search_knowledge", {"query": "What is the capital of France?"})
    assert restricted == missing == {"found": False, "message": NOT_FOUND_MESSAGE}


def test_get_document_section_restricted_equals_missing(services):
    eng = create_mcp(services, stdio_principal=ENG)
    restricted = call(eng, "get_document_section", {"doc_id": "hr-salary-bands", "section_id": "band-structure"})
    missing = call(eng, "get_document_section", {"doc_id": "does-not-exist", "section_id": "x"})
    assert restricted == missing == {"found": False, "message": NOT_FOUND_MESSAGE}
    hr = create_mcp(services, stdio_principal=HR)
    ok = call(hr, "get_document_section", {"doc_id": "hr-salary-bands", "section_id": "band-structure"})
    assert ok["found"] and "130,000" in ok["text"]


def test_list_sources_only_lists_visible_documents(services):
    eng = call(create_mcp(services, stdio_principal=ENG), "list_sources", {})
    assert not any(s["doc_id"].startswith(("hr-", "finance-")) for s in eng["sources"])
    hr = call(create_mcp(services, stdio_principal=HR), "list_sources", {})
    assert any(s["doc_id"] == "hr-leave-policy" and s["version"] == "2.0" for s in hr["sources"])


def test_tool_calls_are_audited(services):
    mcp = create_mcp(services, stdio_principal=ENG)
    call(mcp, "search_knowledge", {"query": "When does the office open and close?"})
    call(mcp, "get_document_section", {"doc_id": "hr-salary-bands", "section_id": "band-structure"})
    lines = [json.loads(l) for l in services.audit.path.read_text().splitlines()]
    assert [(l["team"], l["tool"], l["outcome"]) for l in lines] == [
        ("engineering", "search_knowledge", "found"),
        ("engineering", "get_document_section", "not_found"),
    ]
    assert "130,000" not in services.audit.path.read_text()


def rpc(client, key, method, params=None, id=1):
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    if key:
        headers["X-API-Key"] = key
    return client.post(
        "/mcp", headers=headers, json={"jsonrpc": "2.0", "id": id, "method": method, "params": params or {}}
    )


def tool_result(response):
    return json.loads(response.json()["result"]["content"][0]["text"])


def test_http_transport_team_comes_from_each_requests_key(services):
    app = create_http_app(services)
    with TestClient(app) as client:
        assert rpc(client, None, "tools/list").status_code == 401
        assert rpc(client, "bad", "tools/list").status_code == 401
        args = {"name": "search_knowledge", "arguments": {"query": "How much is a Band C salary per year?"}}
        hr = tool_result(rpc(client, HR_KEY, "tools/call", args))
        eng = tool_result(rpc(client, ENG_KEY, "tools/call", args))
        hr_again = tool_result(rpc(client, HR_KEY, "tools/call", args))
    assert hr["found"] and hr["results"][0]["doc_id"] == "hr-salary-bands"
    assert eng == {"found": False, "message": NOT_FOUND_MESSAGE}
    assert hr_again["found"]
