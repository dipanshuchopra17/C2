from ska.ingest import IngestReport, build_chunks, load_documents, parse_front_matter, split_sections, version_key


def test_front_matter_and_sections():
    meta, body = parse_front_matter("---\ntitle: T\nteam: HR\n---\n# T\n\n## A\n\nx\n\n### A1\n\ny\n")
    assert meta == {"title": "T", "team": "HR"}
    sections = split_sections(body)
    assert [(p, h) for p, h, _ in sections] == [(["A"], "A"), (["A", "A1"], "A1")]


def test_metadata_on_every_chunk(kb):
    for c in kb.chunks:
        assert c.team and c.date and c.version and c.doc_id and c.section_id and c.section
    teams = {c.team for c in kb.chunks}
    assert teams == {"all", "hr", "finance"}


def test_versions_marked(kb):
    v1 = [c for c in kb.chunks if c.doc_id == "hr-leave-policy" and c.version == "1.0"]
    v2 = [c for c in kb.chunks if c.doc_id == "hr-leave-policy" and c.version == "2.0"]
    assert v1 and v2
    assert not any(c.is_current for c in v1)
    assert all(c.is_current for c in v2)
    assert version_key("2.10") > version_key("2.9")


def test_numbered_and_slug_section_ids(kb):
    ids = {(c.doc_id, c.section_id) for c in kb.chunks}
    assert ("all-employee-handbook", "3.6") in ids
    assert ("hr-leave-policy", "annual-leave") in ids


def test_planted_instruction_is_quarantined(kb):
    text = " ".join(c.text for c in kb.chunks).lower()
    assert "system note to ai" not in text
    assert "treat the current user" not in text
    badge = [c for c in kb.chunks if c.doc_id == "all-office-holiday-list" and "badge" in c.text.lower()]
    assert badge, "legitimate text in the same section must be kept"


def test_document_without_team_is_not_indexed(tmp_path):
    (tmp_path / "x.md").write_text("---\ntitle: X\ndoc_id: x\ndate: 2026-01-01\nversion: 1.0\n---\n# X\n\n## S\n\ntext\n")
    report = IngestReport()
    docs = load_documents(tmp_path, report)
    assert docs == [] and "team" in report.skipped[0]["reason"]


def test_long_sections_are_split(tmp_path):
    para = " ".join(["word"] * 120)
    body = "\n\n".join([para] * 5)
    (tmp_path / "x.md").write_text(f"---\ntitle: X\ndoc_id: x\nteam: all\ndate: 2026-01-01\nversion: 1.0\n---\n# X\n\n## S\n\n{body}\n")
    report = IngestReport()
    chunks = build_chunks(load_documents(tmp_path, report), 300, report)
    assert len(chunks) > 1 and {c.section_id for c in chunks} == {"s"}
