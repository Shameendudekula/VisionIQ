"""Request body size limit for authentication endpoints (16 KiB; approved Phase 2.3 decision).

A pure ASGI middleware. For requests under ``path_prefix`` it

- rejects a declared ``Content-Length`` above the limit before reading anything;
- otherwise reads the body itself, counting bytes, so a missing ``Content-Length`` or a chunked
  body cannot get past the limit either, and rejects as soon as the count exceeds it;
- then hands the buffered body (at most the limit) to the application unchanged.

Rejections use the standard 413 envelope with the request ID. It runs after the CSRF
middleware, so ``Origin`` and CSRF rejections come first.
"""

from typing import Final

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from visioniq.core.errors import error_response, request_id_from_scope_state

AUTH_BODY_LIMIT_BYTES: Final = 16 * 1024
PAYLOAD_TOO_LARGE_MESSAGE: Final = "The request body is too large."


class BodySizeLimitMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        path_prefix: str = "/api/v1/auth/",
        max_bytes: int = AUTH_BODY_LIMIT_BYTES,
    ) -> None:
        self.app = app
        self._prefix = path_prefix
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not str(scope.get("path", "")).startswith(self._prefix):
            await self.app(scope, receive, send)
            return
        if self._declared_too_large(Headers(scope=scope)):
            await self._reject(scope, receive, send)
            return

        body = bytearray()
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return  # the client went away; there is nobody to answer
            body += message.get("body", b"")
            if len(body) > self._max_bytes:
                await self._reject(scope, receive, send)
                return
            more = bool(message.get("more_body", False))

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()  # afterwards: disconnect notifications only

        await self.app(scope, replay, send)

    def _declared_too_large(self, headers: Headers) -> bool:
        lengths = headers.getlist("content-length")
        if not lengths:
            return False
        try:
            return any(int(value) > self._max_bytes for value in lengths)
        except ValueError:
            return False  # malformed: the server rejects it, and the body is counted anyway

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send) -> None:
        response = error_response(
            status_code=413,
            code="payload_too_large",
            message=PAYLOAD_TOO_LARGE_MESSAGE,
            request_id=request_id_from_scope_state(scope.get("state")),
            headers={"Connection": "close"},
        )
        await response(scope, receive, send)
