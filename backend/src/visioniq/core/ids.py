"""Identifier generation (ADR-0008).

Entity primary keys are UUID version 7 (RFC 9562): a 48-bit Unix timestamp in milliseconds
followed by 74 random bits. They are time-ordered, so new rows land at the end of B-tree indexes
instead of scattering across pages like UUIDv4, while remaining non-guessable.

Python 3.12 has no ``uuid.uuid7`` (added in 3.14); replace this with the standard library when the
project moves to 3.14+.
"""

import secrets
import time
import uuid

_UNIX_TS_MS_MASK = (1 << 48) - 1
_RAND_A_BITS = 12
_RAND_B_BITS = 62
_VERSION = 0x7
_VARIANT = 0b10  # RFC 9562 variant


def uuid7(timestamp_ms: int | None = None) -> uuid.UUID:
    """Return a new UUIDv7.

    ``timestamp_ms`` exists for tests; production code should call ``uuid7()``. IDs generated in
    the same millisecond are unique but not ordered relative to each other (RFC 9562 permits
    this; no monotonic counter is used).
    """
    unix_ts_ms = time.time_ns() // 1_000_000 if timestamp_ms is None else timestamp_ms
    if not 0 <= unix_ts_ms <= _UNIX_TS_MS_MASK:
        raise ValueError("timestamp_ms must fit in 48 bits")

    rand_a = secrets.randbits(_RAND_A_BITS)
    rand_b = secrets.randbits(_RAND_B_BITS)
    value = (unix_ts_ms << 80) | (_VERSION << 76) | (rand_a << 64) | (_VARIANT << 62) | rand_b
    return uuid.UUID(int=value)


def uuid7_timestamp_ms(value: uuid.UUID) -> int:
    """Extract the millisecond Unix timestamp embedded in a UUIDv7."""
    if value.version != _VERSION:
        raise ValueError("not a version 7 UUID")
    return value.int >> 80
