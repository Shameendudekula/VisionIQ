"""``/api/v1/live/ws``: live detection over a WebSocket (ADR-0015; docs/api-reference.md).

The handshake is refused (HTTP 403) unless it carries exactly one allowed ``Origin``. Every other
refusal happens after the handshake, as an ``error`` message followed by a close code the browser
can read (:class:`~visioniq.modules.live.session.CloseCode`).
"""

from typing import cast

from fastapi import APIRouter, Request, Response, WebSocket
from pydantic import BaseModel

from visioniq.api.deps import ResourcesDep, SettingsDep
from visioniq.core.config import Settings
from visioniq.core.logging import get_logger
from visioniq.core.resources import AppResources
from visioniq.core.security.cookies import no_store
from visioniq.core.security.keys import SecurityKeys
from visioniq.modules.identity.dependencies import CurrentUserDep
from visioniq.modules.identity.resources import AuthResources
from visioniq.modules.live import tickets
from visioniq.modules.live.resources import LiveResources
from visioniq.modules.live.session import (
    Admitted,
    CloseCode,
    LiveConnection,
    authenticate,
    authenticate_session,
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
    offer = tickets.offered(websocket.headers)
    await websocket.accept(subprotocol=tickets.SUBPROTOCOL if offer.subprotocol else None)
    admitted: Admitted | None = None
    if offer.ticket is not None:
        redeemed = await tickets.redeem(
            resources.redis, offer.ticket, origin=websocket.headers.get("origin")
        )
        if redeemed is not None:
            admitted = await authenticate_session(redeemed.token_hash, resources, settings)
            if admitted is not None and admitted.user_id != redeemed.user_id:
                admitted = None
    elif not offer.malformed:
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


class TicketOut(BaseModel):
    ticket: str
    expires_in: int
    subprotocol: str


@router.post("/ws-ticket", summary="A single-use ticket for the live WebSocket")
async def ws_ticket(
    request: Request,
    response: Response,
    current: CurrentUserDep,
    resources: ResourcesDep,
    settings: SettingsDep,
) -> TicketOut:
    """Session cookie and CSRF token required (like every state-changing request), so only the
    signed-in user's own page can obtain one. The ticket is bound to this session and to the
    request's ``Origin`` (already checked against the allow-list by the CSRF middleware)."""
    no_store(response)
    ticket = await tickets.issue(
        resources.redis,
        token_hash=current.session_token_hash,
        user_id=current.user.id,
        origin=request.headers.get("origin", ""),
        ttl_s=settings.live_ws_ticket_ttl_s,
    )
    return TicketOut(
        ticket=ticket, expires_in=settings.live_ws_ticket_ttl_s, subprotocol=tickets.SUBPROTOCOL
    )
