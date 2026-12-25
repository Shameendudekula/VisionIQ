"""``/api/v1/live/ws``: live detection over a WebSocket (ADR-0015; docs/api-reference.md).

The handshake is refused (HTTP 403) unless it carries exactly one allowed ``Origin``. Every other
refusal happens after the handshake, as an ``error`` message followed by a close code the browser
can read (:class:`~visioniq.modules.live.session.CloseCode`).
"""

from typing import cast

from fastapi import APIRouter, WebSocket

from visioniq.core.config import Settings
from visioniq.core.logging import get_logger
from visioniq.core.resources import AppResources
from visioniq.core.security.keys import SecurityKeys
from visioniq.modules.identity.resources import AuthResources
from visioniq.modules.live.resources import LiveResources
from visioniq.modules.live.session import (
    CloseCode,
    LiveConnection,
    authenticate,
    origin_allowed,
    reject,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/live", tags=["live"])


@router.websocket("/ws")
async def live_socket(websocket: WebSocket) -> None:
    state = websocket.app.state
    settings = cast(Settings, state.settings)
    if not origin_allowed(websocket.headers, settings.cors_origins):
        logger.info("live_origin_rejected")
        await websocket.close(code=int(CloseCode.POLICY))
        return
    resources = cast(AppResources, state.resources)
    auth = cast(AuthResources, state.auth)
    keys = cast(SecurityKeys, state.security_keys)
    await websocket.accept()
    admitted = await authenticate(
        websocket.headers, resources, settings, auth.cookie_policy.session_name
    )
    if admitted is None:
        await reject(websocket, "unauthenticated")
        return
    connection = LiveConnection(
        websocket,
        admitted=admitted,
        settings=settings,
        resources=resources,
        live=cast(LiveResources, state.live),
        csrf_key=keys.csrf,
        session_cookie=auth.cookie_policy.session_name,
    )
    await connection.run()
