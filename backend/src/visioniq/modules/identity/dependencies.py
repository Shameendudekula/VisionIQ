"""FastAPI dependencies for authentication and workspace access. Session validation lives here
once, so every route that needs a signed-in user uses the same checks (``CurrentUserDep``); the
workspace a route acts in is resolved here too (``CurrentWorkspaceDep``, ``AccessibleWorkspaceDep``;
rules in :mod:`visioniq.modules.identity.workspaces`)."""

from dataclasses import dataclass
from typing import Annotated, cast

from fastapi import Depends, Request

from visioniq.api.deps import DbSessionDep, SettingsDep
from visioniq.core.errors import NotFoundError
from visioniq.core.security.client_address import ClientAddress, resolve_client_address
from visioniq.core.security.cookies import request_cookies
from visioniq.core.security.direct_upload import STATE_SESSION as DIRECT_UPLOAD_SESSION
from visioniq.core.security.session_tokens import session_token_hash_from_cookie
from visioniq.modules.identity.errors import UnauthenticatedError
from visioniq.modules.identity.models import User
from visioniq.modules.identity.resources import AuthResources
from visioniq.modules.identity.service import IdentityService
from visioniq.modules.identity.workspaces import WorkspaceScope, parse_workspace_id


def get_auth(request: Request) -> AuthResources:
    return cast(AuthResources, request.app.state.auth)


AuthDep = Annotated[AuthResources, Depends(get_auth)]


def get_identity_service(session: DbSessionDep, settings: SettingsDep) -> IdentityService:
    return IdentityService(
        session,
        session_lifetime=settings.session_lifetime,
        idle_timeout=settings.session_idle_timeout,
    )


IdentityServiceDep = Annotated[IdentityService, Depends(get_identity_service)]


def get_client_address(request: Request, auth: AuthDep) -> ClientAddress:
    """The client IP from the trusted-proxy chain or the attested edge proxy only (Uvicorn's
    proxy headers are off)."""
    return resolve_client_address(request.scope, auth.trusted_proxies, auth.edge_proxy)


ClientAddressDep = Annotated[ClientAddress, Depends(get_client_address)]


@dataclass(frozen=True, slots=True)
class CurrentUser:
    user: User
    session_token_hash: bytes


async def get_current_user(
    request: Request, auth: AuthDep, service: IdentityServiceDep
) -> CurrentUser:
    """A valid session: well-formed cookie, known, not revoked, within its absolute and idle
    lifetime, and belonging to an active user with a verified address. Anything else is 401."""
    # A direct upload acts for the session its redeemed ticket was issued to (set only by
    # visioniq.core.security.direct_upload, never from the request); otherwise the cookie.
    token_hash = request.scope.get("state", {}).get(DIRECT_UPLOAD_SESSION)
    if not isinstance(token_hash, bytes):
        cookies = request_cookies(request.headers)
        token_hash = session_token_hash_from_cookie(cookies.get(auth.cookie_policy.session_name))
    if token_hash is None:
        raise UnauthenticatedError
    user = await service.authenticate(token_hash)
    if user is None:
        raise UnauthenticatedError
    return CurrentUser(user=user, session_token_hash=token_hash)


CurrentUserDep = Annotated[CurrentUser, Depends(get_current_user)]


async def get_current_workspace(
    current: CurrentUserDep, service: IdentityServiceDep
) -> WorkspaceScope:
    """The workspace this request acts in: the signed-in user's own, resolved from the session.
    Routes for workspace-owned resources use this, never a workspace ID from the request."""
    workspace = await service.workspace_of(current.user.id)
    return WorkspaceScope(workspace_id=workspace.id, user_id=current.user.id)


CurrentWorkspaceDep = Annotated[WorkspaceScope, Depends(get_current_workspace)]


async def get_accessible_workspace(
    workspace_id: str, current: CurrentUserDep, service: IdentityServiceDep
) -> WorkspaceScope:
    """For a route with a ``{workspace_id}`` path parameter: that workspace, if the signed-in user
    may access it. Malformed, unknown and foreign identifiers all get the same ``404 not_found``.
    Authentication is checked first (``CurrentUserDep``), so without a session the answer is 401
    whatever the identifier."""
    parsed = parse_workspace_id(workspace_id)
    workspace = (
        await service.accessible_workspace(parsed, current.user.id) if parsed is not None else None
    )
    if workspace is None:
        raise NotFoundError
    return WorkspaceScope(workspace_id=workspace.id, user_id=current.user.id)


AccessibleWorkspaceDep = Annotated[WorkspaceScope, Depends(get_accessible_workspace)]
