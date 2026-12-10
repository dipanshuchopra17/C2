import dataclasses
import shutil
from pathlib import Path

import pytest

from ska.access import AuthStore
from ska.assistant import Agent
from ska.config import get_settings
from ska.ingest import ensure_index
from ska.models import Principal
from ska.retriever import KnowledgeBase
from ska.service import Services
from ska.audit import AuditLog

ROOT = Path(__file__).resolve().parent.parent
HR_KEY, FIN_KEY, ENG_KEY = "test-hr-key-0001", "test-fin-key-0002", "test-eng-key-0003"
KEYS = f"hr:hr-tester:{HR_KEY},finance:fin-tester:{FIN_KEY},engineering:eng-tester:{ENG_KEY}"

HR = Principal("hr", "t")
FIN = Principal("finance", "t")
ENG = Principal("engineering", "t")


def _kb(tmp: Path, docs_dir: Path) -> tuple:
    settings = dataclasses.replace(
        get_settings(), docs_dir=docs_dir, index_dir=tmp / "index", audit_log=tmp / "logs" / "audit.jsonl"
    )
    ensure_index(settings)
    return settings, KnowledgeBase.load(settings)


@pytest.fixture(scope="session")
def full(tmp_path_factory):
    return _kb(tmp_path_factory.mktemp("full"), ROOT / "data" / "docs")


@pytest.fixture(scope="session")
def public_only(tmp_path_factory):
    """Same corpus with every restricted document physically removed."""
    tmp = tmp_path_factory.mktemp("public")
    docs = tmp / "docs"
    docs.mkdir()
    for p in (ROOT / "data" / "docs").glob("*.md"):
        if p.name.startswith("all_") or p.name == "employee_handbook.md":
            shutil.copy(p, docs / p.name)
    return _kb(tmp, docs)


@pytest.fixture(scope="session")
def kb(full):
    return full[1]


@pytest.fixture(scope="session")
def agent(full):
    return Agent(full[1], full[0])


@pytest.fixture()
def services(full, tmp_path):
    settings, kb = full
    settings = dataclasses.replace(settings, audit_log=tmp_path / "audit.jsonl")
    auth = AuthStore.from_env(KEYS)
    return Services(settings, kb, auth, AuditLog(settings.audit_log, lambda: auth.secrets_to_scrub), Agent(kb, settings))
