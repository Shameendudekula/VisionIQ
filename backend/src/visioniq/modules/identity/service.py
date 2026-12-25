"""Identity use cases over one request's ``AsyncSession`` (no HTTP, no Redis, no Argon2).

Every method runs its own explicit transaction (``async with session.begin()``) and leaves no
transaction open when it returns, so callers can hash passwords between calls without holding a
database connection, transaction or row lock (approved rule: no Argon2 inside a transaction).
State read before hashing is re-checked under a row lock afterwards; if it changed, nothing is
written.
"""

import uuid
from dataclasses import dataclass
from datetime import timedelta
from ipaddress import IPv4Address, IPv6Address

from sqlalchemy.ext.asyncio import AsyncSession

from visioniq.core.logging import get_logger
from visioniq.modules.identity import repository
from visioniq.modules.identity.admission import EmailRequestKind
from visioniq.modules.identity.errors import (
    VerificationTokenExpiredError,
    VerificationTokenInvalidError,
)
from visioniq.modules.identity.models import PendingRegistration, User, Workspace
from visioniq.modules.notifications.outbox import (
    EmailRequestResult,
    cancel_active_events,
    queue_verification_email,
)

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class SignedIn:
    user: User
    workspace: Workspace


@dataclass(frozen=True, slots=True)
class NewSession:
    token_hash: bytes
    ip_address: IPv4Address | IPv6Address | None
    user_agent: str | None


class IdentityService:
    def __init__(
        self, session: AsyncSession, *, session_lifetime: timedelta, idle_timeout: timedelta
    ) -> None:
        self._session = session
        self._session_lifetime = session_lifetime
        self._idle_timeout = idle_timeout

    # ── Register and resend ───────────────────────────────────

    async def request_verification_email(self, kind: EmailRequestKind, email: str) -> None:
        """Queue a verification email when appropriate. Returns nothing and raises nothing about
        the address: the API answers every case with the same 202.

        | Address state        | register                     | resend                  |
        |----------------------|------------------------------|-------------------------|
        | verified account     | nothing                      | nothing                 |
        | pending registration | refreshed; email unless merged | refreshed; email unless merged |
        | unknown              | registration and email       | nothing                 |
        """
        session = self._session
        async with session.begin():
            # Registration lock first, then the users check: a verification committing
            # concurrently is then always seen (it deletes the registration under this lock).
            registration = await repository.lock_registration_by_email(session, email)
            if registration is None:
                if kind is EmailRequestKind.RESEND or await repository.user_exists(session, email):
                    result = None
                else:
                    registration_id = await repository.insert_registration(session, email)
                    if registration_id is None:  # a concurrent request created it: lock that one
                        registration = await repository.lock_registration_by_email(session, email)
                        result = await self._refresh_and_queue(registration)
                    else:
                        result = await queue_verification_email(session, registration_id)
            elif await repository.user_exists(session, email):
                result = None  # defensive: verification deletes the registration it completes
            else:
                result = await self._refresh_and_queue(registration)
        logger.info(
            "verification_email_requested",
            kind=kind.value,
            result=result.value if result is not None else "ignored",
        )

    async def _refresh_and_queue(
        self, registration: PendingRegistration | None
    ) -> EmailRequestResult | None:
        if registration is None:  # deleted meanwhile (verified or expired): nothing to do
            return None
        await repository.refresh_registration(self._session, registration.id)
        return await queue_verification_email(self._session, registration.id)

    # ── Verify email ──────────────────────────────────────────

    async def check_verification_token(self, token_hash: bytes) -> None:
        """Raise unless the token is currently usable. Read-only; run before hashing."""
        async with self._session.begin():
            state = await repository.token_state(self._session, token_hash)
        if state is None:
            raise VerificationTokenInvalidError
        if state.expired:
            raise VerificationTokenExpiredError

    async def complete_verification(
        self, token_hash: bytes, *, password_hash: str, display_name: str
    ) -> uuid.UUID:
        """Create the verified account and its workspace, consume the registration (and with
        it every token for it), and cancel its active email — all in one transaction."""
        session = self._session
        async with session.begin():
            state = await repository.token_state(session, token_hash)
            if state is None:
                raise VerificationTokenInvalidError
            registration = await repository.lock_registration(session, state.registration_id)
            if (
                registration is None or registration.reset_user_id is not None
            ):  # used concurrently, or expired and pruned
                raise VerificationTokenInvalidError
            # Re-check under the lock: the token may have been replaced in the meantime.
            state = await repository.token_state(session, token_hash)
            if state is None or state.registration_id != registration.id:
                raise VerificationTokenInvalidError
            if state.expired:
                raise VerificationTokenExpiredError
            user_id = await repository.insert_verified_user(
                session,
                email=registration.email,
                password_hash=password_hash,
                display_name=display_name,
            )
            if user_id is None:  # the address already has an account: never overwrite it
                raise VerificationTokenInvalidError
            await repository.insert_personal_workspace(session, user_id)
            await session.execute(cancel_active_events(registration.id))
            await repository.delete_registration(session, registration.id)
        logger.info("email_verified", user_id=str(user_id))
        return user_id

    # ── Login and sessions ────────────────────────────────────

    async def find_user(self, email: str) -> User | None:
        async with self._session.begin():
            return await repository.get_user_by_email(self._session, email)

    async def complete_login(
        self,
        *,
        user_id: uuid.UUID,
        verified_hash: str,
        new_password_hash: str | None,
        new_session: NewSession,
        incoming_token_hash: bytes | None,
    ) -> SignedIn | None:
        """Issue the session, unless the account changed since its password was verified (then
        nothing is written and the caller answers with the generic error)."""
        session = self._session
        async with session.begin():
            user = await repository.lock_user(session, user_id)
            if user is None or not _may_sign_in(user, verified_hash):
                return None
            if incoming_token_hash is not None:
                await repository.revoke_session(session, incoming_token_hash)
            from visioniq.modules.account.audit import record

            record(session, "login_succeeded", user_id)
            await repository.record_login(session, user_id, new_password_hash=new_password_hash)
            await self._insert_session(user_id, new_session)
            workspace = await self._workspace(user_id)
            await session.refresh(user)
        return SignedIn(user=user, workspace=workspace)

    async def authenticate(self, token_hash: bytes) -> User | None:
        session = self._session
        async with session.begin():
            active = await repository.find_active_session(
                session, token_hash, idle_timeout=self._idle_timeout
            )
            if active is None:
                return None
            if active.needs_touch:
                await repository.touch_session(session, active.session_id)
        return active.user

    async def workspace_of(self, user_id: uuid.UUID) -> Workspace:
        async with self._session.begin():
            return await self._workspace(user_id)

    async def accessible_workspace(
        self, workspace_id: uuid.UUID, user_id: uuid.UUID
    ) -> Workspace | None:
        """The workspace if ``user_id`` may access it, else ``None`` (unknown and foreign alike)."""
        async with self._session.begin():
            return await repository.accessible_workspace(self._session, workspace_id, user_id)

    async def logout(self, token_hash: bytes) -> None:
        async with self._session.begin():
            await repository.revoke_session(self._session, token_hash)

    async def update_display_name(
        self, user_id: uuid.UUID, display_name: str, theme: str | None = None
    ) -> SignedIn:
        session = self._session
        async with session.begin():
            await repository.set_display_name(session, user_id, display_name)
            user = await repository.lock_user(session, user_id)
            if user is None:  # pragma: no cover - the caller's session row references the user
                raise RuntimeError("authenticated user disappeared")
            if theme is not None:
                user.theme = theme
            workspace = await self._workspace(user_id)
        return SignedIn(user=user, workspace=workspace)

    async def change_password(
        self,
        *,
        user_id: uuid.UUID,
        verified_hash: str,
        new_password_hash: str,
        new_session: NewSession,
    ) -> bool:
        """Replace the hash, revoke every session (the current one too) and create a fresh one.
        False, with nothing written, if the hash changed since it was verified (a concurrent
        change won) or the account can no longer sign in."""
        from visioniq.modules.identity.recovery import clear_reset

        session = self._session
        async with session.begin():
            await clear_reset(session, user_id)
            user = await repository.lock_user(session, user_id)
            if user is None or not _may_sign_in(user, verified_hash):
                return False
            await repository.set_password_hash(session, user_id, new_password_hash)
            await repository.revoke_all_sessions(session, user_id)
            await self._insert_session(user_id, new_session)
        logger.info("password_changed", user_id=str(user_id))
        return True

    async def _insert_session(self, user_id: uuid.UUID, new_session: NewSession) -> None:
        await repository.insert_session(
            self._session,
            user_id=user_id,
            token_hash=new_session.token_hash,
            lifetime=self._session_lifetime,
            ip_address=new_session.ip_address,
            user_agent=new_session.user_agent,
        )

    async def _workspace(self, user_id: uuid.UUID) -> Workspace:
        workspace = await repository.personal_workspace(self._session, user_id)
        if workspace is None:  # pragma: no cover - created atomically with every account
            raise RuntimeError("account has no personal workspace")
        return workspace


def _may_sign_in(user: User, verified_hash: str) -> bool:
    return (
        user.password_hash == verified_hash
        and user.is_active
        and user.email_verified_at is not None
    )
