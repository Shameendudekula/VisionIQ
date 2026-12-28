"""Single-use WebSocket tickets (``POST /api/v1/live/ws-ticket``; docs/security.md).

When the browser cannot send the session cookie on the WebSocket handshake (the cloud deployment
opens the socket directly to the API's own address, which is a different site from the web app),
it first asks for a ticket over the normal, cookie-authenticated and CSRF-checked HTTP API, then
offers the ticket in ``Sec-WebSocket-Protocol``: ``["visioniq.v1", "ticket.<ticket>"]``. A ticket
never appears in a URL, so it is not written to access logs or browser history.

A ticket is:

- **random** (256 bits) and stored only as its SHA-256, so a Redis dump does not contain it;
- **short-lived** (``VISIONIQ_LIVE_WS_TICKET_TTL_S``, 30 s by default);
- **single-use**: redeemed with ``GETDEL``, so a replay finds nothing;
- **bound** to the session that requested it (its token hash) and to the requesting ``Origin``;
  at redemption the session is checked again, so a ticket from a session that has since been
  signed out or revoked is worthless, and the socket re-validates that session periodically.

The cookie handshake keeps working unchanged (local deployments, same-site setups).
"""

import hashlib
import json
import re
import secrets
import uuid
from dataclasses import dataclass
from typing import Final

from redis.asyncio import Redis
from starlette.datastructures import Headers

SUBPROTOCOL: Final = "visioniq.v1"
TICKET_PREFIX: Final = "ticket."
KEY_PREFIX: Final = "visioniq:ws-ticket:"
_TICKET = re.compile(r"[A-Za-z0-9_-]{43}")


@dataclass(frozen=True, slots=True)
class Offer:
    """What the client offered in ``Sec-WebSocket-Protocol``."""

    subprotocol: bool  # "visioniq.v1" was offered: the server must select it
    ticket: str | None
    malformed: bool  # a ticket entry that is not a well-formed ticket


def offered(headers: Headers) -> Offer:
    items = [
        item.strip()
        for value in headers.getlist("sec-websocket-protocol")
        for item in value.split(",")
        if item.strip()
    ]
    tickets = [item[len(TICKET_PREFIX) :] for item in items if item.startswith(TICKET_PREFIX)]
    malformed = len(tickets) > 1 or any(not _TICKET.fullmatch(t) for t in tickets)
    ticket = tickets[0] if len(tickets) == 1 and not malformed else None
    return Offer(SUBPROTOCOL in items, ticket, malformed)


def _key(ticket: str) -> str:
    return KEY_PREFIX + hashlib.sha256(ticket.encode()).hexdigest()


async def issue(
    redis: Redis, *, token_hash: bytes, user_id: uuid.UUID, origin: str, ttl_s: int
) -> str:
    ticket = secrets.token_urlsafe(32)
    record = json.dumps({"t": token_hash.hex(), "u": str(user_id), "o": origin})
    await redis.set(_key(ticket), record, ex=ttl_s, nx=True)
    return ticket


@dataclass(frozen=True, slots=True)
class Redeemed:
    token_hash: bytes
    user_id: uuid.UUID


async def redeem(redis: Redis, ticket: str, *, origin: str | None) -> Redeemed | None:
    """Consume the ticket (whatever the outcome) and return its binding if it is valid for
    ``origin``. Expired, replayed, unknown or cross-origin tickets give ``None``."""
    raw = await redis.getdel(_key(ticket))
    if raw is None:
        return None
    try:
        record = json.loads(raw)
        token_hash = bytes.fromhex(record["t"])
        user_id = uuid.UUID(record["u"])
        bound_origin = record["o"]
    except (ValueError, KeyError, TypeError):
        return None
    if origin is None or not secrets.compare_digest(str(bound_origin), origin):
        return None
    return Redeemed(token_hash, user_id)
