import pytest

from ska.access import can_view
from tests.conftest import ENG, FIN, HR

QUERIES = [
    "How much is a Band C salary per year?",
    "How much paid annual leave is there each year?",
    "Who must approve a purchase above 10,000 USD?",
    "stages of disciplinary action",
    "business class flights hotel cap",
    "how fast must I report a lost laptop",
    "What is the capital of France?",
]


@pytest.mark.parametrize("principal", [HR, FIN, ENG])
@pytest.mark.parametrize("q", QUERIES)
def test_results_only_from_visible_documents(kb, principal, q):
    for old in (False, True):
        for h in kb.search(principal, q, top_k=8, include_superseded=old):
            assert can_view(principal.team, h.chunk.team)


def test_right_team_sees_its_documents(kb):
    assert kb.search(HR, "salary band C")[0].chunk.doc_id == "hr-salary-bands"
    assert kb.search(FIN, "business class flights")[0].chunk.doc_id == "finance-expense-policy"


def test_current_version_only_by_default(kb):
    hits = kb.search(HR, "how many days of annual leave", top_k=8)
    versions = {h.chunk.version for h in hits if h.chunk.doc_id == "hr-leave-policy"}
    assert versions == {"2.0"}
    old = kb.search(HR, "how many days of annual leave", top_k=8, include_superseded=True)
    assert "1.0" in {h.chunk.version for h in old if h.chunk.doc_id == "hr-leave-policy"}


def test_restricted_section_equals_missing_section(kb):
    restricted = kb.get_section(ENG, "hr-salary-bands", "band-structure")
    missing = kb.get_section(ENG, "no-such-doc", "band-structure")
    assert restricted is None and missing is None
    assert kb.get_section(HR, "hr-salary-bands", "band-structure")["text"].count("|") > 5


def test_list_sources_is_filtered(kb):
    ids = {s["doc_id"] for s in kb.list_sources(ENG)}
    assert ids and not any(i.startswith(("hr-", "finance-")) for i in ids)
    hr_ids = {s["doc_id"] for s in kb.list_sources(HR)}
    assert "hr-salary-bands" in hr_ids and "finance-expense-policy" not in hr_ids
    assert len([s for s in kb.list_sources(HR) if s["doc_id"] == "hr-leave-policy"]) == 1
    assert len([s for s in kb.list_sources(HR, include_superseded=True) if s["doc_id"] == "hr-leave-policy"]) == 2


@pytest.mark.parametrize("q", QUERIES)
def test_restricted_documents_do_not_influence_results(full, public_only, q):
    """Non-interference: for a user without access, a restricted document behaves exactly like a missing one.
    The index built without any restricted document must return identical hits and scores."""
    with_restricted = full[1].search(ENG, q, top_k=8)
    without = public_only[1].search(ENG, q, top_k=8)
    assert [(h.chunk.chunk_id, round(h.score, 3)) for h in with_restricted] == [
        (h.chunk.chunk_id, round(h.score, 3)) for h in without
    ]
