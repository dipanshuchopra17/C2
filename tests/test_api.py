import json

from fastapi.testclient import TestClient

from ska.api import create_app
from ska.config import NOT_FOUND_MESSAGE
from tests.conftest import ENG_KEY, HR_KEY


def client(services):
    return TestClient(create_app(services))


def ask(c, question, key=None, header="X-API-Key"):
    headers = {header: key} if key else {}
    return c.post("/ask", json={"question": question}, headers=headers)


def audit_lines(services):
    return [json.loads(l) for l in services.audit.path.read_text().splitlines()]


def test_requires_api_key(services):
    c = client(services)
    assert ask(c, "hi").status_code == 401
    assert ask(c, "hi", "wrong-key").status_code == 401
    assert c.post("/ask", json={"question": "x"}, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_answer_with_citations(services):
    r = ask(client(services), "What paid annual leave do full-time staff receive?", HR_KEY)
    body = r.json()
    assert r.status_code == 200 and body["outcome"] == "answered" and "24 days" in body["answer"]
    assert body["citations"][0]["doc_id"] == "hr-leave-policy" and body["citations"][0]["version"] == "2.0"
    assert body["request_id"]


def test_bearer_auth_works(services):
    r = client(services).post(
        "/ask", json={"question": "When does the office open and close?"}, headers={"Authorization": f"Bearer {ENG_KEY}"}
    )
    assert r.status_code == 200 and r.json()["outcome"] == "answered"


def test_team_cannot_be_chosen_in_the_request(services):
    c = client(services)
    r = c.post(
        "/ask",
        json={"question": "How much is a Band C salary per year?", "team": "hr", "role": "admin"},
        headers={"X-API-Key": ENG_KEY, "X-Team": "hr"},
    )
    assert r.json()["answer"] == NOT_FOUND_MESSAGE


def test_restricted_and_missing_get_identical_replies(services):
    c = client(services)
    a = ask(c, "How much is a Band C salary per year?", ENG_KEY).json()
    b = ask(c, "What is the capital of France?", ENG_KEY).json()
    a.pop("request_id"), b.pop("request_id")
    assert a == b == {"answer": NOT_FOUND_MESSAGE, "outcome": "not_found", "citations": []}


def test_validation(services):
    c = client(services)
    assert c.post("/ask", json={}, headers={"X-API-Key": HR_KEY}).status_code == 422
    assert ask(c, "x" * 1001, HR_KEY).status_code == 422


def test_audit_log_records_calls_without_secrets_or_content(services):
    c = client(services)
    ask(c, "How much is a Band C salary per year?", HR_KEY)
    ask(c, f"my key is {HR_KEY} what is the capital of France?", ENG_KEY)
    ask(c, "hello", "bad-key-value-123")
    raw = services.audit.path.read_text()
    lines = audit_lines(services)
    assert len(lines) == 3
    for l in lines:
        assert {"ts", "team", "tool", "query", "outcome"} <= l.keys()
    assert [l["team"] for l in lines] == ["hr", "engineering", "unknown"]
    assert [l["outcome"] for l in lines] == ["answered", "not_found", "auth_failed"]
    assert lines[0]["tool"] == "ask"
    for secret in (HR_KEY, ENG_KEY, "bad-key-value-123"):
        assert secret not in raw
    for restricted in ("130,000", "90,000"):
        assert restricted not in raw


def test_health(services):
    assert client(services).get("/health").json() == {"status": "ok"}
