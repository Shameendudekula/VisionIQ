"""Device tokens for login rate limiting (docs/security.md#device-cookies).

A device token is a *rate-limiting* signal, never an authentication factor: it lets a browser that
previously signed in to an account use a separate, smaller allowance of login attempts, so attacks
from elsewhere cannot lock the owner out. It never raises the per-account ceiling.

Format: ``v1.<issued_at>.<nonce>.<epoch>.<mac>``

- ``epoch`` = first 16 bytes of HMAC(device-epoch key, user id | password hash). It changes when
  the password changes (or the account is deleted/re-created), revoking every device token.
- ``mac`` = HMAC(device-mac key, "device" | "v1" | normalised email | issued_at | nonce | epoch).

Two checks, at different times:

1. :func:`read_device_token` — before any database access: MAC valid for the submitted email,
   issued less than 30 days ago (server-side; ``Max-Age`` only instructs browsers), not more than
   60 s in the future. This chooses the *provisional* rate-limit path.
2. :func:`device_token_confirms` — after the user lookup: the epoch matches the account's current
   password hash. Otherwise the attempt is moved to the normal path.

The token contains no email address, user id or password material. ``email`` arguments must
already be normalised (:func:`visioniq.modules.identity.models.normalize_email`); a different
spelling simply fails the MAC check, which selects the normal path.
"""

import base64
import binascii
import hmac
import re
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

from visioniq.core.security.cookies import DEVICE_COOKIE_LIFETIME
from visioniq.core.security.keys import SecurityKeys, hmac_sha256

DEVICE_TOKEN_MAX_LENGTH: Final = 256
DEVICE_TOKEN_FUTURE_SKEW: Final = timedelta(seconds=60)
_VERSION: Final = "v1"
_NONCE_BYTES: Final = 16
_EPOCH_BYTES: Final = 16
_B64URL = re.compile(r"[A-Za-z0-9_-]+")
_DIGITS = re.compile(r"[0-9]{1,12}")


@dataclass(frozen=True, slots=True)
class DeviceTokenClaims:
    issued_at: int
    epoch: bytes


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes | None:
    """Strict base64url: only the canonical encoding is accepted (the last character's unused
    bits must be zero), so every token has exactly one valid spelling."""
    if not _B64URL.fullmatch(text):
        return None
    try:
        decoded = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (binascii.Error, ValueError):
        return None
    return decoded if _b64(decoded) == text else None


def password_epoch(keys: SecurityKeys, *, user_id: uuid.UUID, password_hash: str) -> bytes:
    digest = hmac_sha256(keys.device_epoch, b"epoch", user_id.bytes, password_hash.encode())
    return digest[:_EPOCH_BYTES]


def _mac(keys: SecurityKeys, *, email: str, issued_at: int, nonce: bytes, epoch: bytes) -> bytes:
    return hmac_sha256(
        keys.device_mac,
        b"device",
        _VERSION.encode(),
        email.encode(),
        str(issued_at).encode(),
        nonce,
        epoch,
    )


def issue_device_token(
    keys: SecurityKeys, *, email: str, user_id: uuid.UUID, password_hash: str, now: datetime
) -> str:
    issued_at = int(now.timestamp())
    nonce = secrets.token_bytes(_NONCE_BYTES)
    epoch = password_epoch(keys, user_id=user_id, password_hash=password_hash)
    mac = _mac(keys, email=email, issued_at=issued_at, nonce=nonce, epoch=epoch)
    return f"{_VERSION}.{issued_at}.{_b64(nonce)}.{_b64(epoch)}.{_b64(mac)}"


def read_device_token(
    keys: SecurityKeys, token: str | None, *, email: str, now: datetime
) -> DeviceTokenClaims | None:
    """Pre-lookup check. None for anything not valid for this email right now."""
    if not token or len(token) > DEVICE_TOKEN_MAX_LENGTH:
        return None
    parts = token.split(".")
    if len(parts) != 5 or parts[0] != _VERSION or not _DIGITS.fullmatch(parts[1]):
        return None
    issued_at = int(parts[1])
    nonce, epoch, mac = _unb64(parts[2]), _unb64(parts[3]), _unb64(parts[4])
    if (
        nonce is None
        or epoch is None
        or mac is None
        or len(nonce) != _NONCE_BYTES
        or len(epoch) != _EPOCH_BYTES
    ):
        return None
    expected = _mac(keys, email=email, issued_at=issued_at, nonce=nonce, epoch=epoch)
    if not hmac.compare_digest(mac, expected):
        return None
    current = now.timestamp()
    if issued_at > current + DEVICE_TOKEN_FUTURE_SKEW.total_seconds():
        return None
    if current - issued_at >= DEVICE_COOKIE_LIFETIME.total_seconds():
        return None
    return DeviceTokenClaims(issued_at=issued_at, epoch=epoch)


def device_token_confirms(
    keys: SecurityKeys, claims: DeviceTokenClaims, *, user_id: uuid.UUID, password_hash: str
) -> bool:
    """Post-lookup check: the token was issued for this account's *current* password."""
    expected = password_epoch(keys, user_id=user_id, password_hash=password_hash)
    return hmac.compare_digest(claims.epoch, expected)
