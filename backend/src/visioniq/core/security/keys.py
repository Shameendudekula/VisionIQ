"""Key derivation and HMAC helpers.

One master secret (``VISIONIQ_SECRET_KEY``) is never used directly: each purpose gets its own
derived key, so a value produced for one purpose (e.g. a CSRF token) can never be valid for
another (e.g. a device cookie).
"""

import hashlib
import hmac
import secrets
from dataclasses import dataclass, field
from enum import StrEnum

from visioniq.core.config import Environment, Settings
from visioniq.core.logging import get_logger

logger = get_logger(__name__)

_DERIVATION_PREFIX = b"visioniq:"
_ephemeral_master_key: bytes | None = None


class KeyPurpose(StrEnum):
    CSRF = "csrf/v1"
    RATE_LIMIT = "rate-limit-keys/v1"
    DEVICE_MAC = "device-mac/v1"
    DEVICE_EPOCH = "device-epoch/v1"


def derive_key(master_key: bytes, purpose: KeyPurpose) -> bytes:
    """A 32-byte key for one purpose (HMAC-SHA256 of the purpose label under the master key)."""
    return hmac.new(
        master_key, _DERIVATION_PREFIX + purpose.value.encode(), hashlib.sha256
    ).digest()


def encode_parts(*parts: bytes) -> bytes:
    """Unambiguous concatenation: each part is prefixed with its 4-byte length, so ``("ab", "c")``
    and ``("a", "bc")`` never produce the same HMAC input."""
    return b"".join(len(part).to_bytes(4, "big") + part for part in parts)


def hmac_sha256(key: bytes, *parts: bytes) -> bytes:
    return hmac.new(key, encode_parts(*parts), hashlib.sha256).digest()


@dataclass(frozen=True, slots=True)
class SecurityKeys:
    """Derived keys. ``repr`` never shows key material."""

    csrf: bytes = field(repr=False)
    rate_limit: bytes = field(repr=False)
    device_mac: bytes = field(repr=False)
    device_epoch: bytes = field(repr=False)

    @classmethod
    def from_master_key(cls, master_key: bytes) -> "SecurityKeys":
        return cls(
            csrf=derive_key(master_key, KeyPurpose.CSRF),
            rate_limit=derive_key(master_key, KeyPurpose.RATE_LIMIT),
            device_mac=derive_key(master_key, KeyPurpose.DEVICE_MAC),
            device_epoch=derive_key(master_key, KeyPurpose.DEVICE_EPOCH),
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> "SecurityKeys":
        return cls.from_master_key(master_key_from_settings(settings))


def master_key_from_settings(settings: Settings) -> bytes:
    """The configured master key, or (development/test only) a random key for this process.

    A random key means CSRF tokens and device cookies stop validating when the process restarts;
    set ``VISIONIQ_SECRET_KEY`` in ``backend/.env`` to keep them across reloads.
    """
    if settings.secret_key is not None:
        return settings.secret_key.get_secret_value().encode()
    if settings.environment is Environment.PRODUCTION:  # pragma: no cover - rejected by Settings
        raise RuntimeError("VISIONIQ_SECRET_KEY is required in production")
    global _ephemeral_master_key  # one random key per process, by design
    if _ephemeral_master_key is None:
        _ephemeral_master_key = secrets.token_bytes(32)
        logger.warning(
            "secret_key_ephemeral",
            detail="VISIONIQ_SECRET_KEY is not set; using a random key for this process. "
            "CSRF tokens and device cookies will not survive a restart.",
        )
    return _ephemeral_master_key
