from pathlib import Path

import pytest

from tests.conftest import TEST_SECRET_KEY, LogReader, make_settings
from visioniq.core.security import keys
from visioniq.core.security.keys import (
    KeyPurpose,
    SecurityKeys,
    derive_key,
    hmac_sha256,
    master_key_from_settings,
)

MASTER = b"m" * 16 + b"0123456789abcdef"


def test_each_purpose_gets_a_distinct_32_byte_key() -> None:
    derived = {purpose: derive_key(MASTER, purpose) for purpose in KeyPurpose}

    assert all(len(key) == 32 for key in derived.values())
    assert len(set(derived.values())) == len(KeyPurpose)
    assert derive_key(MASTER, KeyPurpose.CSRF) == derived[KeyPurpose.CSRF]
    assert derive_key(MASTER[::-1], KeyPurpose.CSRF) != derived[KeyPurpose.CSRF]


def test_hmac_inputs_are_length_prefixed() -> None:
    assert hmac_sha256(MASTER, b"ab", b"c") != hmac_sha256(MASTER, b"a", b"bc")
    assert hmac_sha256(MASTER, b"abc") != hmac_sha256(MASTER, b"ab", b"c")


def test_security_keys_repr_never_shows_key_material() -> None:
    security_keys = SecurityKeys.from_master_key(MASTER)

    text = repr(security_keys)
    for value in (security_keys.csrf, security_keys.rate_limit, security_keys.device_mac):
        assert value.hex() not in text
        assert str(value) not in text


def test_configured_secret_key_is_used(tmp_path: Path) -> None:
    assert master_key_from_settings(make_settings(tmp_path)) == TEST_SECRET_KEY.encode()


def test_without_a_secret_key_development_uses_one_random_key_per_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, json_logs: LogReader
) -> None:
    monkeypatch.setattr(keys, "_ephemeral_master_key", None)
    settings = make_settings(tmp_path, secret_key=None)

    first = master_key_from_settings(settings)
    second = master_key_from_settings(settings)

    logs = json_logs()
    assert first == second
    assert len(first) == 32
    assert [entry["event"] for entry in logs] == ["secret_key_ephemeral"]
    assert logs[0]["level"] == "warning"
    assert first.hex() not in str(logs)
