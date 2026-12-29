"""``/api/v1/auth`` routes (contracts in docs/api-design.md; flows in docs/security.md).

Routes only compose: admission (Redis limits, Argon2 slots), the identity service (one
transaction per step) and cookies. Argon2 always runs between service calls, never inside one.
"""

import asyncio
import time
from ipaddress import IPv4Address, IPv6Address
from typing import Final

from fastapi import APIRouter, Request, Response, status

from visioniq.api.deps import SettingsDep
from visioniq.core.config import Settings
from visioniq.core.errors import AppError
from visioniq.core.logging import get_logger
from visioniq.core.security.cookies import (
    clear_session_cookies,
    no_store,
    request_cookies,
    set_csrf_cookie,
    set_device_cookie,
    set_session_cookies,
)
from visioniq.core.security.csrf import issue_csrf_token, verify_csrf_token
from visioniq.core.security.invites import InviteCheck, check_invite
from visioniq.core.security.opaque_tokens import token_hash_from_value
from visioniq.core.security.passwords import HashingCapacityError, PasswordHasher
from visioniq.core.security.session_tokens import (
    NewSessionToken,
    generate_session_token,
    session_token_hash_from_cookie,
)
from visioniq.modules.identity.admission import EmailRequestKind, LoginOutcome, UserCredentials
from visioniq.modules.identity.dependencies import (
    AuthDep,
    ClientAddressDep,
    CurrentUserDep,
    IdentityServiceDep,
)
from visioniq.modules.identity.errors import (
    CurrentPasswordIncorrectError,
    InvalidCredentialsError,
    InvitationExpiredError,
    InvitationInvalidError,
    InvitationRequiredError,
    UnauthenticatedError,
    VerificationTokenInvalidError,
)
from visioniq.modules.identity.resources import AuthResources
from visioniq.modules.identity.schemas import (
    AcceptedResponse,
    ChangePasswordRequest,
    CurrentUserResponse,
    EmailRequest,
    LoginRequest,
    PublicUser,
    PublicWorkspace,
    RegisterRequest,
    UpdateMeRequest,
    VerifiedResponse,
    VerifyEmailRequest,
)
from visioniq.modules.identity.service import NewSession, SignedIn

logger = get_logger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])

# P6: register and resend never answer sooner than this, whatever the address's state. The wait
# is an asyncio sleep after the transaction has committed and the reservation is settled, so it
# holds no thread, database connection or hashing slot.
MINIMUM_RESPONSE_S: Final = 0.3


async def _respond_no_sooner_than(started: float) -> None:
    remaining = MINIMUM_RESPONSE_S - (time.monotonic() - started)
    if remaining > 0:
        await asyncio.sleep(remaining)


async def _email_request(
    kind: EmailRequestKind,
    body: EmailRequest,
    response: Response,
    auth: AuthResources,
    service: IdentityServiceDep,
    client: ClientAddressDep,
) -> AcceptedResponse:
    started = time.monotonic()
    no_store(response)
    try:
        await auth.admission.admit_email_request(kind, email=body.email, client=client)
        await service.request_verification_email(kind, body.email)
    except AppError:
        await _respond_no_sooner_than(started)
        raise
    await _respond_no_sooner_than(started)
    return AcceptedResponse()


def _require_invitation(settings: Settings, body: RegisterRequest) -> None:
    """Invitation-only deployments: the invitation must be signed for this address and unexpired.
    Checked before any rate-limit reservation, database access or email."""
    if not settings.registration_invite_only:
        return
    if not body.invite:
        raise InvitationRequiredError
    assert settings.invite_secret is not None  # enforced by Settings
    secret = settings.invite_secret.get_secret_value().encode()
    result = check_invite(secret, str(body.email), body.invite)
    if result is InviteCheck.EXPIRED:
        raise InvitationExpiredError
    if result is not InviteCheck.VALID:
        raise InvitationInvalidError


@router.post("/register", status_code=status.HTTP_202_ACCEPTED, summary="Start registration")
async def register(
    body: RegisterRequest,
    response: Response,
    auth: AuthDep,
    service: IdentityServiceDep,
    client: ClientAddressDep,
    settings: SettingsDep,
) -> AcceptedResponse:
    """Always 202 with the same body, whether the address is new, pending or already has an
    account. No cookies are set. A verification email follows only for new or pending
    addresses. On invitation-only deployments a missing, invalid or expired invitation is 403
    (``invitation_required``, ``invitation_invalid``, ``invitation_expired``) whatever the
    address's state."""
    started = time.monotonic()
    try:
        _require_invitation(settings, body)
    except AppError:
        await _respond_no_sooner_than(started)
        raise
    return await _email_request(EmailRequestKind.REGISTER, body, response, auth, service, client)


@router.post(
    "/resend-verification",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Send the verification email again",
)
async def resend_verification(
    body: EmailRequest,
    response: Response,
    auth: AuthDep,
    service: IdentityServiceDep,
    client: ClientAddressDep,
) -> AcceptedResponse:
    """Always 202 with the same body as registration. Emails only pending registrations."""
    return await _email_request(EmailRequestKind.RESEND, body, response, auth, service, client)


@router.post("/verify-email", status_code=status.HTTP_201_CREATED, summary="Verify an address")
async def verify_email(
    body: VerifyEmailRequest,
    response: Response,
    auth: AuthDep,
    service: IdentityServiceDep,
    client: ClientAddressDep,
) -> VerifiedResponse:
    """Use an emailed token to create the account with the chosen password and display name.
    Does not sign in (P3). 400 ``verification_token_invalid`` or ``verification_token_expired``.
    """
    no_store(response)
    async with auth.admission.verification(client=client) as attempt:
        token_hash = token_hash_from_value(body.token)
        if token_hash is None:
            raise VerificationTokenInvalidError
        await service.check_verification_token(token_hash)  # before any hashing work
        password_hash = await attempt.hash_password(body.password)
        await service.complete_verification(
            token_hash, password_hash=password_hash, display_name=body.display_name
        )
    return VerifiedResponse()


@router.post("/login", summary="Sign in")
async def login(
    body: LoginRequest,
    request: Request,
    response: Response,
    auth: AuthDep,
    service: IdentityServiceDep,
    client: ClientAddressDep,
) -> CurrentUserResponse:
    """401 ``invalid_credentials`` for an unknown address, a wrong password and an inactive or
    unverified account alike. Cookies are set only after a verified password and a committed
    session."""
    cookies = request_cookies(request.headers)
    policy = auth.cookie_policy
    async with auth.admission.login(
        email=body.email, client=client, device_token=cookies.get(policy.device_name)
    ) as attempt:
        user = await service.find_user(body.email)
        credentials = UserCredentials.of(user) if user is not None else None
        confirmed = await attempt.confirm(credentials)
        result = await confirmed.verify(body.password)
        if result.outcome is not LoginOutcome.VERIFIED or credentials is None:
            logger.info("login_failed", outcome=result.outcome.value)
            raise InvalidCredentialsError
        new_hash = await _rehash(auth.hasher, body.password) if result.needs_rehash else None
        token = generate_session_token()
        signed_in = await service.complete_login(
            user_id=credentials.id,
            verified_hash=credentials.password_hash,
            new_password_hash=new_hash,
            new_session=_new_session(token, request, client.ip),
            incoming_token_hash=session_token_hash_from_cookie(cookies.get(policy.session_name)),
        )
        if signed_in is None:  # changed since verification (e.g. password changed, disabled)
            logger.info("login_failed", outcome="account_changed")
            raise InvalidCredentialsError
        confirmed.session_issued()
    _issue_cookies(response, auth, token, signed_in)
    logger.info("login_succeeded", user_id=str(signed_in.user.id))
    return _current_user_response(signed_in)


@router.get("/me", summary="Current user")
async def read_me(
    request: Request,
    response: Response,
    current: CurrentUserDep,
    auth: AuthDep,
    service: IdentityServiceDep,
) -> CurrentUserResponse:
    """Re-issues the CSRF cookie when it is missing or not valid for this session."""
    no_store(response)
    csrf_cookie = request_cookies(request.headers).get(auth.cookie_policy.csrf_name)
    if csrf_cookie is None or not verify_csrf_token(
        auth.security_keys.csrf, current.session_token_hash, csrf_cookie
    ):
        set_csrf_cookie(
            response,
            auth.cookie_policy,
            issue_csrf_token(auth.security_keys.csrf, current.session_token_hash),
        )
    workspace = await service.workspace_of(current.user.id)
    return _current_user_response(SignedIn(user=current.user, workspace=workspace))


@router.patch("/me", summary="Update the display name")
async def update_me(
    body: UpdateMeRequest, response: Response, current: CurrentUserDep, service: IdentityServiceDep
) -> CurrentUserResponse:
    """Display name and theme may change; any other field (``email`` included) is a 422."""
    no_store(response)
    return _current_user_response(
        await service.update_display_name(current.user.id, body.display_name, body.theme)
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, summary="Sign out")
async def logout(request: Request, auth: AuthDep, service: IdentityServiceDep) -> Response:
    """Always 204: revokes the presented session if there is one and clears the session and CSRF
    cookies. Origin and, with a session cookie, CSRF checks still apply (middleware)."""
    token_hash = session_token_hash_from_cookie(
        request_cookies(request.headers).get(auth.cookie_policy.session_name)
    )
    if token_hash is not None:
        await service.logout(token_hash)
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    clear_session_cookies(response, auth.cookie_policy)
    return response


@router.post("/password", status_code=status.HTTP_204_NO_CONTENT, summary="Change password")
async def change_password(
    body: ChangePasswordRequest,
    request: Request,
    current: CurrentUserDep,
    auth: AuthDep,
    service: IdentityServiceDep,
    client: ClientAddressDep,
) -> Response:
    """403 ``invalid_credentials`` for a wrong current password. On success every session,
    this one included, is revoked and a fresh session, CSRF and device cookie are issued (the
    device cookie is bound to the new password, so older ones stop counting). If another change
    won a race, 401 and nothing is written."""
    user_id = current.user.id
    verified_hash = current.user.password_hash  # captured before any later reload
    async with auth.admission.password_change(user_id=user_id) as attempt:
        if not await attempt.verify_current(verified_hash, body.current_password):
            raise CurrentPasswordIncorrectError
        new_hash = await attempt.hash_new(body.new_password)
        token = generate_session_token()
        changed = await service.change_password(
            user_id=user_id,
            verified_hash=verified_hash,
            new_password_hash=new_hash,
            new_session=_new_session(token, request, client.ip),
        )
        if not changed:
            raise UnauthenticatedError
        attempt.succeeded()
    signed_in = SignedIn(user=current.user, workspace=await service.workspace_of(user_id))
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    _issue_cookies(response, auth, token, signed_in, password_hash=new_hash)
    return response


# ── helpers ───────────────────────────────────────────────────


async def _rehash(hasher: PasswordHasher, password: str) -> str | None:
    """P18: with no free hashing slot the login proceeds without the rehash (retried next
    time)."""
    try:
        return await hasher.hash(password)
    except HashingCapacityError:
        logger.info("password_rehash_skipped", reason="no_slot")
        return None


def _new_session(
    token: NewSessionToken, request: Request, ip: IPv4Address | IPv6Address | None
) -> NewSession:
    return NewSession(
        token_hash=token.token_hash, ip_address=ip, user_agent=request.headers.get("user-agent")
    )


def _issue_cookies(
    response: Response,
    auth: AuthResources,
    token: NewSessionToken,
    signed_in: SignedIn,
    *,
    password_hash: str | None = None,
) -> None:
    policy = auth.cookie_policy
    set_session_cookies(
        response,
        policy,
        session_token=token.cookie_value,
        csrf_token=issue_csrf_token(auth.security_keys.csrf, token.token_hash),
    )
    user = signed_in.user
    credentials = UserCredentials(
        id=user.id,
        password_hash=password_hash or user.password_hash,
        is_active=user.is_active,
        email_verified=user.email_verified_at is not None,
    )
    set_device_cookie(
        response, policy, auth.admission.issue_device_token(email=user.email, user=credentials)
    )


def _current_user_response(signed_in: SignedIn) -> CurrentUserResponse:
    user, workspace = signed_in.user, signed_in.workspace
    return CurrentUserResponse(
        user=PublicUser(
            id=user.id,
            theme=user.theme,
            email=user.email,
            display_name=user.display_name,
            created_at=user.created_at,
        ),
        workspace=PublicWorkspace(id=workspace.id, name=workspace.name),
    )
