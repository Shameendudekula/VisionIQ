"""Refuse HTTP requests that did not come through the attested edge proxy (cloud deployments).

Active only when ``VISIONIQ_EDGE_PROXY_SECRET`` is set (docs/cloud-deployment.md). The edge
(Vercel) sets ``X-VisionIQ-Edge`` on every request it proxies, replacing any value a visitor
sent; a request straight to the API's own address lacks it and is refused before routing, so the
proxy's checks and the client-address rules cannot be bypassed. Health probes are exempt (the
platform calls them directly), and so is the WebSocket handshake, which browsers open directly
to the API (Vercel does not proxy WebSockets) and which is protected by its exact ``Origin``
check and a single-use ticket (``/api/v1/live/ws-ticket``). Direct uploads are let through once
their own middleware has redeemed their single-use ticket (``core/security/direct_upload.py``).
"""

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from visioniq.core.errors import error_response, request_id_from_scope_state
from visioniq.core.logging import get_logger
from visioniq.core.security.client_address import EDGE_EXEMPT_PREFIX, EdgeProxy
from visioniq.core.security.direct_upload import STATE_FLAG as DIRECT_UPLOAD_FLAG

logger = get_logger(__name__)


class EdgeProxyMiddleware:
    def __init__(self, app: ASGIApp, *, edge: EdgeProxy) -> None:
        self.app = app
        self._edge = edge

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or not self._edge
            or scope["path"].startswith(EDGE_EXEMPT_PREFIX)
            or scope.get("state", {}).get(DIRECT_UPLOAD_FLAG) is True
            or self._edge.attested(Headers(scope=scope))
        ):
            await self.app(scope, receive, send)
            return
        logger.info("edge_bypass_rejected", method=scope["method"], path=scope["path"])
        response = error_response(
            status_code=403,
            code="forbidden",
            message="Use the application's address.",
            request_id=request_id_from_scope_state(scope.get("state")),
        )
        await response(scope, receive, send)
