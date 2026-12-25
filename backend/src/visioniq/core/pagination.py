"""Keyset (cursor) pagination for lists ordered newest first (docs/api-design.md#pagination).

The cursor is an opaque base64url encoding of the last item's ``(created_at, id)``. It carries no
authority: every query is still scoped to the session's workspace, so a cursor taken from another
workspace's list (or edited by hand) can only select rows the caller may already see.
"""

import base64
import binascii
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Final

DEFAULT_PAGE_SIZE: Final = 20
MAX_PAGE_SIZE: Final = 100
CURSOR_MAX_LENGTH: Final = 200


@dataclass(frozen=True, slots=True)
class Cursor:
    created_at: datetime
    id: uuid.UUID


def encode_cursor(cursor: Cursor) -> str:
    text = f"{cursor.created_at.isoformat()}|{cursor.id}"
    return base64.urlsafe_b64encode(text.encode("ascii")).rstrip(b"=").decode("ascii")


def decode_cursor(value: str) -> Cursor | None:
    """The cursor ``value`` encodes, or ``None`` if it is not one this API produced."""
    if not value or len(value) > CURSOR_MAX_LENGTH:
        return None
    try:
        raw = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
        created_text, id_text = raw.decode("ascii").split("|")
        created_at = datetime.fromisoformat(created_text)
        identifier = uuid.UUID(id_text)
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    if created_at.tzinfo is None or encode_cursor(Cursor(created_at, identifier)) != value:
        return None  # only the canonical spelling is accepted
    return Cursor(created_at=created_at, id=identifier)
