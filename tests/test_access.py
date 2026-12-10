import pytest

from ska.access import AuthStore, can_view, extract_key, hash_key
from tests.conftest import ENG_KEY, HR_KEY, KEYS


def test_visibility_rule():
    assert can_view("hr", "all") and can_view("hr", "hr")
    assert not can_view("hr", "finance") and not can_view("engineering", "hr")
    assert not can_view("", "hr")


def test_authenticate():
    auth = AuthStore.from_env(KEYS)
    assert auth.authenticate(HR_KEY).team == "hr"
    assert auth.authenticate(ENG_KEY).team == "engineering"
    assert auth.authenticate("nope") is None and auth.authenticate("") is None and auth.authenticate(None) is None


def test_hashed_keys_supported():
    auth = AuthStore.from_env(f"finance:f:sha256={hash_key('secret-value')}")
    assert auth.authenticate("secret-value").team == "finance"
    assert auth.secrets_to_scrub == []


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        AuthStore.from_env("justakey")


def test_extract_key():
    assert extract_key("a", None) == "a"
    assert extract_key(None, "Bearer tok") == "tok"
    assert extract_key(None, "Basic x") is None
