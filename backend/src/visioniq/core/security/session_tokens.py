"""Opaque session tokens (ADR-0006).

The session cookie carries an opaque token from :mod:`visioniq.core.security.opaque_tokens`:
32 random bytes as 43 base64url characters. The database stores only ``sha256(raw bytes)``
(``sessions.token_hash``, exactly 32 bytes), so a leaked database contains nothing that can be
replayed as a cookie. Parsing is strict: anything that is not the canonical encoding of exactly
32 bytes is treated as "no session" without touching the database.
"""

from dataclasses import dataclass, field
from typing import Final

from visioniq.core.security.opaque_tokens import (
    TOKEN_BYTES,
    TOKEN_LENGTH,
    generate_token,
    hash_token,
    parse_token,
    token_hash_from_value,
)

SESSION_TOKEN_BYTES: Final = TOKEN_BYTES
SESSION_TOKEN_LENGTH: Final = TOKEN_LENGTH


@dataclass(frozen=True, slots=True)
class NewSessionToken:
    """A freshly generated token. ``cookie_value`` goes to the browser, ``token_hash`` to the
    database. ``repr`` never shows the cookie value."""

    cookie_value: str = field(repr=False)
    token_hash: bytes = field(repr=False)


def hash_session_token(raw: bytes) -> bytes:
    return hash_token(raw)


def generate_session_token() -> NewSessionToken:
    token = generate_token()
    return NewSessionToken(cookie_value=token.value, token_hash=token.token_hash)


def parse_session_token(cookie_value: str | None) -> bytes | None:
    """The raw token bytes, or None for anything that is not a well-formed token."""
    return parse_token(cookie_value)


def session_token_hash_from_cookie(cookie_value: str | None) -> bytes | None:
    return token_hash_from_value(cookie_value)
