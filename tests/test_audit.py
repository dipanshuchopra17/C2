from ska.audit import scrub


def test_scrub_known_and_generic_secrets():
    assert "abc123secret" not in scrub("use abc123secret now", ["abc123secret"])
    assert "[REDACTED]" in scrub("Authorization: Bearer abcdef", [])
    assert "[REDACTED]" in scrub("key sk-ant-abcdefghijk", [])
    assert "[REDACTED]" in scrub("a" * 40, [])
    assert scrub("How many leave days?", []) == "How many leave days?"
    assert len(scrub("word " * 200, [])) == 500
