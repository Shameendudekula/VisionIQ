import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest

from visioniq.core.ids import uuid7
from visioniq.core.security.device_cookies import (
    DEVICE_TOKEN_MAX_LENGTH,
    device_token_confirms,
    issue_device_token,
    password_epoch,
    read_device_token,
)
from visioniq.core.security.keys import SecurityKeys

KEYS = SecurityKeys.from_master_key(b"device-cookie-test-master-key-0123456789")
EMAIL = "alice@example.test"
USER_ID = uuid7()
PASSWORD_HASH = "$argon2id$v=19$m=65536,t=3,p=4$c2FsdA$aGFzaA"
NOW = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)


def _issue(now: datetime = NOW, **overrides: object) -> str:
    values: dict[str, object] = {
        "email": EMAIL,
        "user_id": USER_ID,
        "password_hash": PASSWORD_HASH,
        "now": now,
    }
    values.update(overrides)
    return issue_device_token(KEYS, **values)  # type: ignore[arg-type]


def test_round_trip_and_confirmation() -> None:
    claims = read_device_token(KEYS, _issue(), email=EMAIL, now=NOW)

    assert claims is not None
    assert claims.issued_at == int(NOW.timestamp())
    assert device_token_confirms(KEYS, claims, user_id=USER_ID, password_hash=PASSWORD_HASH)


def test_token_is_bound_to_the_email() -> None:
    token = _issue()

    assert read_device_token(KEYS, token, email="mallory@example.test", now=NOW) is None
    # Callers pass normalised emails; another spelling fails closed (normal path).
    assert read_device_token(KEYS, token, email=EMAIL.upper(), now=NOW) is None


def test_password_change_or_another_account_revokes_the_token() -> None:
    claims = read_device_token(KEYS, _issue(), email=EMAIL, now=NOW)
    assert claims is not None

    assert not device_token_confirms(
        KEYS, claims, user_id=USER_ID, password_hash=PASSWORD_HASH + "-changed"
    )
    assert not device_token_confirms(KEYS, claims, user_id=uuid7(), password_hash=PASSWORD_HASH)


def test_epoch_depends_on_user_and_password_hash() -> None:
    base = password_epoch(KEYS, user_id=USER_ID, password_hash=PASSWORD_HASH)

    assert len(base) == 16
    assert password_epoch(KEYS, user_id=uuid7(), password_hash=PASSWORD_HASH) != base
    assert password_epoch(KEYS, user_id=USER_ID, password_hash=PASSWORD_HASH + "x") != base


@pytest.mark.parametrize(
    ("issued_offset", "valid"),
    [
        (timedelta(days=30), False),  # exactly 30 days old: expired server-side
        (timedelta(days=29, hours=23), True),
        (-timedelta(seconds=61), False),  # issued too far in the future
        (-timedelta(seconds=59), True),
    ],
    ids=["30-days", "just-under-30-days", "61s-future", "59s-future"],
)
def test_lifetime_and_clock_skew_are_enforced_server_side(
    issued_offset: timedelta, valid: bool
) -> None:
    token = _issue(now=NOW - issued_offset)

    assert (read_device_token(KEYS, token, email=EMAIL, now=NOW) is not None) is valid


def _replace_part(index: int, value: str) -> Callable[[str], str]:
    def mutate(token: str) -> str:
        parts = token.split(".")
        parts[index] = value
        return ".".join(parts)

    return mutate


def _flip_part(index: int) -> Callable[[str], str]:
    def mutate(token: str) -> str:
        parts = token.split(".")
        parts[index] = parts[index][:-1] + ("A" if parts[index][-1] != "A" else "B")
        return ".".join(parts)

    return mutate


@pytest.mark.parametrize(
    "mutate",
    [
        _replace_part(0, "v2"),
        _replace_part(1, str(int(NOW.timestamp()) - 1)),
        _replace_part(1, "-5"),
        _flip_part(2),
        _flip_part(3),
        _flip_part(4),
        _replace_part(3, "!!!!"),
        lambda t: t.rsplit(".", 1)[0],
        lambda t: t + ".extra",
        lambda t: t + "A" * DEVICE_TOKEN_MAX_LENGTH,
        lambda t: "",
    ],
    ids=[
        "version",
        "issued-at",
        "negative-time",
        "nonce",
        "epoch",
        "mac",
        "bad-chars",
        "missing-part",
        "extra-part",
        "oversized",
        "empty",
    ],
)
def test_tampered_or_malformed_tokens_are_rejected(mutate: Callable[[str], str]) -> None:
    assert read_device_token(KEYS, mutate(_issue()), email=EMAIL, now=NOW) is None


def test_token_from_another_secret_key_is_rejected() -> None:
    other = SecurityKeys.from_master_key(b"another-deployment-master-key-987654321")
    token = issue_device_token(
        other, email=EMAIL, user_id=USER_ID, password_hash=PASSWORD_HASH, now=NOW
    )

    assert read_device_token(KEYS, token, email=EMAIL, now=NOW) is None
    assert read_device_token(KEYS, None, email=EMAIL, now=NOW) is None


def test_token_contains_no_identifying_or_password_material() -> None:
    token = _issue()

    for secret in (EMAIL, "alice", USER_ID.hex, str(USER_ID), PASSWORD_HASH, "argon2"):
        assert secret not in token
    assert isinstance(USER_ID, uuid.UUID)


def test_base64_of_an_impossible_length_is_rejected() -> None:
    parts = _issue().split(".")
    parts[2] = "AAAAA"  # 5 characters can never be valid base64

    assert read_device_token(KEYS, ".".join(parts), email=EMAIL, now=NOW) is None
