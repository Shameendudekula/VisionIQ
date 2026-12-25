"""Per-request context: request IDs, access logs, security headers and the last-resort 500.

Implemented as pure ASGI middleware (not ``BaseHTTPMiddleware``) so it does not buffer streaming
responses and keeps context variables in the same task as the endpoint.
"""

import re
import time
import uuid

import structlog
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from visioniq.core.errors import INTERNAL_ERROR_MESSAGE, error_response
from visioniq.core.logging import get_logger

REQUEST_ID_HEADER = "X-Request-ID"
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
)

_QUIET_PATH_PREFIXES = ("/api/v1/health/",)

access_logger = get_logger("visioniq.access")
error_logger = get_logger("visioniq.errors")


def resolve_request_id(incoming: str | None) -> str:
    """Accept a well-formed client-supplied ID (for tracing across services), else mint one.

    Untrusted IDs are validated so they cannot inject newlines or huge values into logs.
    """
    if incoming and _VALID_REQUEST_ID.fullmatch(incoming):
        return incoming
    return uuid.uuid4().hex


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        request_id = resolve_request_id(Headers(scope=scope).get(REQUEST_ID_HEADER))
        scope.setdefault("state", {})["request_id"] = request_id

        with structlog.contextvars.bound_contextvars(request_id=request_id):
            if scope["type"] == "websocket":
                await self.app(scope, receive, send)
                return
            await self._handle_http(scope, receive, send, request_id)

    async def _handle_http(
        self, scope: Scope, receive: Receive, send: Send, request_id: str
    ) -> None:
        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_with_context(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = message["status"]
                headers = MutableHeaders(scope=message)
                headers[REQUEST_ID_HEADER] = request_id
                for name, value in SECURITY_HEADERS:
                    headers.setdefault(name, value)
            await send(message)

        try:
            await self.app(scope, receive, send_with_context)
        except Exception:
            error_logger.exception(
                "unhandled_exception", method=scope.get("method"), path=scope.get("path")
            )
            if response_started:
                # Headers are already on the wire; the server will close the connection.
                raise
            status_code = 500
            response = error_response(
                status_code=500,
                code="internal_error",
                message=INTERNAL_ERROR_MESSAGE,
                request_id=request_id,
            )
            await response(scope, receive, send_with_context)
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            path: str = scope.get("path", "")
            log = (
                access_logger.debug if path.startswith(_QUIET_PATH_PREFIXES) else access_logger.info
            )
            # Path only — query strings can carry tokens or personal data.
            log(
                "http_request",
                method=scope.get("method"),
                path=path,
                status_code=status_code,
                duration_ms=duration_ms,
            )
