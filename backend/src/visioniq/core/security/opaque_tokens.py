"""Opaque bearer tokens: 32 random bytes, strict base64url, stored only as SHA-256 (ADR-0006).

Shared by session cookies (:mod:`visioniq.core.security.session_tokens`) and email-verification
links (ADR-0010). The client holds 43 base64url characters; the database stores only
``sha256(raw bytes)`` (exactly 32 bytes). A leaked database therefore contains nothing that can be
replayed, and because the token has 256 bits of entropy an unkeyed hash is sufficient.

Parsing is strict: anything that is not the canonical encoding of exactly 32 bytes is rejected
without touching the database.
"""

import base64
import binascii
import hashlib
import re
import secrets
from dataclasses import dataclass, field
from typing import Final

TOKEN_BYTES: Final = 32
TOKEN_LENGTH: Final = 43  # base64url without padding
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")


@dataclass(frozen=True, slots=True)
class NewOpaqueToken:
    """A freshly generated token. ``value`` goes to the client, ``token_hash`` to the database.
    ``repr`` shows neither."""

    value: str = field(repr=False)
    token_hash: bytes = field(repr=False)


def hash_token(raw: bytes) -> bytes:
    if len(raw) != TOKEN_BYTES:
        raise ValueError("an opaque token is exactly 32 bytes")
    return hashlib.sha256(raw).digest()


def _encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def generate_token() -> NewOpaqueToken:
    raw = secrets.token_bytes(TOKEN_BYTES)
    return NewOpaqueToken(value=_encode(raw), token_hash=hash_token(raw))


def parse_token(value: str | None) -> bytes | None:
    """The raw token bytes, or None for anything that is not a well-formed token."""
    if value is None or not _TOKEN_PATTERN.fullmatch(value):
        return None
    try:
        raw = base64.urlsafe_b64decode(value + "=")
    except (binascii.Error, ValueError):  # pragma: no cover - excluded by the pattern
        return None
    # Reject non-canonical encodings (the last character carries 2 unused bits), so each token
    # has exactly one valid representation.
    if len(raw) != TOKEN_BYTES or _encode(raw) != value:
        return None
    return raw


def token_hash_from_value(value: str | None) -> bytes | None:
    """SHA-256 of a well-formed token, or None (nothing to look up) for anything else."""
    raw = parse_token(value)
    return None if raw is None else hash_token(raw)
