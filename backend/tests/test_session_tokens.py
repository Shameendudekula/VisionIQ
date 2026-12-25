import base64
import hashlib
import re

import pytest

from visioniq.core.security.session_tokens import (
    SESSION_TOKEN_LENGTH,
    generate_session_token,
    hash_session_token,
    parse_session_token,
    session_token_hash_from_cookie,
)
from visioniq.modules.identity.models import SESSION_TOKEN_HASH_BYTES

# SHA-256 of 32 zero bytes (independently known value).
ZERO_TOKEN_SHA256 = "66687aadf862bd776c8fc18b8e9f8e20089714856ee233b3902a591d0d5f2925"


def test_generated_token_is_43_base64url_characters_for_32_random_bytes() -> None:
    token = generate_session_token()

    assert len(token.cookie_value) == SESSION_TOKEN_LENGTH
    assert re.fullmatch(r"[A-Za-z0-9_-]{43}", token.cookie_value)
    raw = parse_session_token(token.cookie_value)
    assert raw is not None
    assert len(raw) == 32
    assert token.token_hash == hashlib.sha256(raw).digest()


def test_token_hash_fits_the_database_constraint() -> None:
    assert len(generate_session_token().token_hash) == SESSION_TOKEN_HASH_BYTES


def test_hash_matches_a_known_sha256_vector() -> None:
    assert hash_session_token(bytes(32)).hex() == ZERO_TOKEN_SHA256


def test_tokens_are_unique() -> None:
    values = {generate_session_token().cookie_value for _ in range(10_000)}

    assert len(values) == 10_000


def test_repr_never_shows_the_token_or_its_hash() -> None:
    token = generate_session_token()

    assert token.cookie_value not in repr(token)
    assert token.token_hash.hex() not in repr(token)


def test_hash_from_cookie_matches_the_generated_hash() -> None:
    token = generate_session_token()

    assert session_token_hash_from_cookie(token.cookie_value) == token.token_hash
    assert session_token_hash_from_cookie(None) is None


def _non_canonical(value: str) -> str:
    """Same bytes, different last character (the 2 unused low bits set)."""
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    return value[:-1] + alphabet[alphabet.index(value[-1]) | 1]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda v: "",
        lambda v: v[:-1],
        lambda v: v + "A",
        lambda v: v + "=",
        lambda v: v[:-1] + "+",
        lambda v: v[:-1] + "/",
        lambda v: v[:-1] + "é",
        lambda v: " " + v[1:],
        lambda v: v * 2,
        _non_canonical,
    ],
    ids=[
        "empty",
        "42-chars",
        "44-chars",
        "padding",
        "plus",
        "slash",
        "non-ascii",
        "space",
        "doubled",
        "non-canonical",
    ],
)
def test_malformed_cookie_values_are_not_tokens(mutate: object) -> None:
    raw = bytes(range(32))
    valid = base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
    assert parse_session_token(valid) == raw

    assert callable(mutate)
    assert parse_session_token(mutate(valid)) is None


@pytest.mark.parametrize("length", [0, 16, 31, 33, 64])
def test_only_32_byte_tokens_can_be_hashed(length: int) -> None:
    with pytest.raises(ValueError, match="32 bytes"):
        hash_session_token(bytes(length))
