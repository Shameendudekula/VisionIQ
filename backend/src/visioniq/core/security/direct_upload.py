"""Uploads sent straight to the API's own address, bypassing the edge proxy (cloud deployments).

The edge (Vercel) proxies every API request, but its limits suit small requests: the request-body
limit of an external rewrite is not documented, and uploads count against the free plan's origin
transfer. With ``VISIONIQ_DIRECT_UPLOAD_ENABLED`` the browser instead:

1. asks for a ticket through the edge: ``POST /api/v1/media/upload-ticket`` (session cookie and
   CSRF token, like any other request), naming the upload endpoint;
2. sends the upload to ``/api/v1/direct/<endpoint>`` on the API's own address, with the ticket in
   ``X-VisionIQ-Upload-Ticket`` and no cookies.

:class:`DirectUploadMiddleware` redeems the ticket (single use: ``GETDEL``; it expires after
``VISIONIQ_DIRECT_UPLOAD_TICKET_TTL_S``), checks that the request comes from exactly one allowed
``Origin``, and that the ticket was issued for this endpoint. It then hands the request to the
ordinary upload route under its ordinary path, acting for the session the ticket was issued to:
the session is validated again there (a revoked session cannot upload), and every upload check
(type, size, body limit, pixels, storage) applies unchanged. The edge check and the CSRF check are
skipped for this request only, because the ticket (unguessable, single use, bound to the session
and obtained through both checks) and the Origin check stand in for them. A request without a
valid ticket is refused before any body is read.
"""

import hashlib
import json
import secrets
from typing import Any, Final

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from visioniq.core.errors import error_response, request_id_from_scope_state
from visioniq.core.logging import get_logger

logger = get_logger(__name__)

DIRECT_PREFIX: Final = "/api/v1/direct"
TICKET_HEADER: Final = "x-visioniq-upload-ticket"
TICKET_PREFIX: Final = "visioniq:upload-ticket:"
# Upload endpoints that may be reached directly: their path below /api/v1.
DIRECT_ENDPOINTS: Final = frozenset({"/media/images", "/media/videos", "/media/containers"})
STATE_FLAG: Final = "direct_upload"
STATE_SESSION: Final = "direct_upload_session"


def new_ticket() -> str:
    return secrets.token_urlsafe(32)


def ticket_key(ticket: str) -> str:
    return TICKET_PREFIX + hashlib.sha256(ticket.encode()).hexdigest()


async def issue_ticket(redis: Any, *, endpoint: str, session_hash: bytes, ttl_s: int) -> str:
    """Store a single-use ticket for one upload to ``endpoint`` by this session (one command)."""
    if endpoint not in DIRECT_ENDPOINTS:
        raise ValueError("not a direct upload endpoint")
    ticket = new_ticket()
    value = json.dumps({"endpoint": endpoint, "session": session_hash.hex()})
    await redis.set(ticket_key(ticket), value, ex=ttl_s)
    return ticket


class DirectUploadMiddleware:
    def __init__(self, app: ASGIApp, *, allowed_origins: list[str]) -> None:
        self.app = app
        self._origins = frozenset(allowed_origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith(DIRECT_PREFIX + "/"):
            await self.app(scope, receive, send)
            return
        endpoint = scope["path"][len(DIRECT_PREFIX) :]
        headers = Headers(scope=scope)
        origins = headers.getlist("origin")
        origin = origins[0] if len(origins) == 1 and origins[0] in self._origins else None
        if endpoint not in DIRECT_ENDPOINTS:
            await self._refuse(scope, receive, send, 404, "not_found", "Not found.", origin)
            return
        if origin is None:
            logger.info("direct_upload_refused", reason="origin", endpoint=endpoint)
            await self._refuse(
                scope, receive, send, 403, "forbidden", "Use the application's address.", None
            )
            return
        state = scope.setdefault("state", {})
        if scope["method"] == "OPTIONS":  # the CORS preflight: answered by the CORS middleware
            state[STATE_FLAG] = True
            await self.app(self._rewritten(scope, endpoint), receive, send)
            return
        if scope["method"] != "POST":
            await self._refuse(
                scope, receive, send, 405, "method_not_allowed", "Method not allowed.", origin
            )
            return
        tickets = headers.getlist(TICKET_HEADER)
        record = None
        if len(tickets) == 1 and 0 < len(tickets[0]) <= 128:
            redis = scope["app"].state.resources.redis
            raw = await redis.getdel(ticket_key(tickets[0]))
            record = json.loads(raw) if raw else None
        if record is None or record.get("endpoint") != endpoint:
            logger.info("direct_upload_refused", reason="ticket", endpoint=endpoint)
            await self._refuse(
                scope,
                receive,
                send,
                401,
                "upload_ticket_invalid",
                "The upload could not be authorised. Please try the upload again.",
                origin,
            )
            return
        state[STATE_FLAG] = True
        state[STATE_SESSION] = bytes.fromhex(record["session"])
        await self.app(self._rewritten(scope, endpoint), receive, send)

    @staticmethod
    def _rewritten(scope: Scope, endpoint: str) -> Scope:
        path = "/api/v1" + endpoint
        return {**scope, "path": path, "raw_path": path.encode()}

    @staticmethod
    async def _refuse(
        scope: Scope,
        receive: Receive,
        send: Send,
        status: int,
        code: str,
        message: str,
        origin: str | None,
    ) -> None:
        response = error_response(
            status_code=status,
            code=code,
            message=message,
            request_id=request_id_from_scope_state(scope.get("state")),
        )
        if origin is not None:  # let the page read the reason
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
        await response(scope, receive, send)
