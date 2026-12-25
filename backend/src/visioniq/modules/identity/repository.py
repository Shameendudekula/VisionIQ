"""Identity queries. Every function runs inside a transaction the caller owns; none commits.

Lock order (ADR-0010): a transaction that locks both a pending registration and one of its
outbox events locks the registration first. Functions here lock at most a registration or a
user row; the outbox producer statements run under the caller's registration lock.
"""

import uuid
from dataclasses import dataclass
from datetime import timedelta
from ipaddress import IPv4Address, IPv6Address
from typing import Final

from sqlalchemy import delete, exists, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from visioniq.modules.identity.models import (
    USER_AGENT_MAX_LENGTH,
    EmailVerificationToken,
    PendingRegistration,
    User,
    UserSession,
    Workspace,
)
from visioniq.modules.identity.workspaces import access_condition

REGISTRATION_TTL: Final = timedelta(days=7)
PERSONAL_WORKSPACE_NAME: Final = "Personal"
# last_seen_at is written at most this often, so reading a session is usually write-free.
LAST_SEEN_RESOLUTION: Final = timedelta(minutes=5)


# ── Pending registrations ─────────────────────────────────────


async def lock_registration_by_email(
    session: AsyncSession, email: str
) -> PendingRegistration | None:
    return await session.scalar(
        select(PendingRegistration)
        .where(PendingRegistration.email == email)
        .with_for_update()
        .execution_options(populate_existing=True)
    )


async def lock_registration(
    session: AsyncSession, registration_id: uuid.UUID
) -> PendingRegistration | None:
    return await session.scalar(
        select(PendingRegistration)
        .where(PendingRegistration.id == registration_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )


async def insert_registration(session: AsyncSession, email: str) -> uuid.UUID | None:
    """Create a registration; None if one for this address already exists (concurrent insert).
    The new row is locked by this transaction until it ends."""
    return await session.scalar(
        pg_insert(PendingRegistration)
        .values(email=email, expires_at=func.now() + REGISTRATION_TTL)
        .on_conflict_do_nothing(index_elements=[PendingRegistration.email])
        .returning(PendingRegistration.id)
    )


async def refresh_registration(session: AsyncSession, registration_id: uuid.UUID) -> None:
    """A new request extends the registration to 7 days after it."""
    await session.execute(
        update(PendingRegistration)
        .where(PendingRegistration.id == registration_id)
        .values(last_requested_at=func.now(), expires_at=func.now() + REGISTRATION_TTL)
    )


async def delete_registration(session: AsyncSession, registration_id: uuid.UUID) -> None:
    """Deletes its tokens too (cascade). Its events must already be finished or cancelled."""
    await session.execute(
        delete(PendingRegistration).where(PendingRegistration.id == registration_id)
    )


# ── Verification tokens ───────────────────────────────────────


@dataclass(frozen=True, slots=True)
class TokenState:
    registration_id: uuid.UUID
    expired: bool


async def token_state(session: AsyncSession, token_hash: bytes) -> TokenState | None:
    """The token's registration and whether it has expired; None if the token is unknown, was
    replaced or used, or is bound to a different address than its registration."""
    row = (
        await session.execute(
            select(
                EmailVerificationToken.registration_id,
                (
                    (EmailVerificationToken.expires_at <= func.now())
                    | (PendingRegistration.expires_at <= func.now())
                ).label("expired"),
            )
            .join(
                PendingRegistration,
                (PendingRegistration.id == EmailVerificationToken.registration_id)
                & (PendingRegistration.email == EmailVerificationToken.email),
            )
            .where(EmailVerificationToken.token_hash == token_hash)
        )
    ).one_or_none()
    if row is None:
        return None
    return TokenState(registration_id=row.registration_id, expired=bool(row.expired))


# ── Users ─────────────────────────────────────────────────────


async def user_exists(session: AsyncSession, email: str) -> bool:
    return bool(await session.scalar(select(exists().where(User.email == email))))


async def get_user_by_email(session: AsyncSession, email: str) -> User | None:
    return await session.scalar(
        select(User).where(User.email == email).execution_options(populate_existing=True)
    )


async def lock_user(session: AsyncSession, user_id: uuid.UUID) -> User | None:
    """The user row, locked and freshly loaded (``populate_existing``): a re-check under the
    lock must never see values cached by an earlier transaction of the same session."""
    return await session.scalar(
        select(User)
        .where(User.id == user_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )


async def insert_verified_user(
    session: AsyncSession, *, email: str, password_hash: str, display_name: str
) -> uuid.UUID | None:
    """Create a verified account; None if the address already has one (nothing is written)."""
    return await session.scalar(
        pg_insert(User)
        .values(
            email=email,
            password_hash=password_hash,
            display_name=display_name,
            email_verified_at=func.now(),
        )
        .on_conflict_do_nothing(index_elements=[User.email])
        .returning(User.id)
    )


async def insert_personal_workspace(session: AsyncSession, owner_id: uuid.UUID) -> None:
    session.add(Workspace(owner_id=owner_id, name=PERSONAL_WORKSPACE_NAME))
    await session.flush()


async def personal_workspace(session: AsyncSession, owner_id: uuid.UUID) -> Workspace | None:
    return await session.scalar(
        select(Workspace)
        .where(Workspace.owner_id == owner_id)
        .order_by(Workspace.created_at, Workspace.id)
        .limit(1)
    )


async def accessible_workspace(
    session: AsyncSession, workspace_id: uuid.UUID, user_id: uuid.UUID
) -> Workspace | None:
    """The workspace, only if ``user_id`` may access it. The access rule is part of the query,
    so a workspace the user may not access is never loaded."""
    return await session.scalar(
        select(Workspace).where(Workspace.id == workspace_id, access_condition(user_id))
    )


async def set_display_name(session: AsyncSession, user_id: uuid.UUID, display_name: str) -> None:
    await session.execute(update(User).where(User.id == user_id).values(display_name=display_name))


async def record_login(
    session: AsyncSession, user_id: uuid.UUID, *, new_password_hash: str | None
) -> None:
    values: dict[str, object] = {"last_login_at": func.now()}
    if new_password_hash is not None:
        values["password_hash"] = new_password_hash
    await session.execute(update(User).where(User.id == user_id).values(**values))


async def set_password_hash(session: AsyncSession, user_id: uuid.UUID, password_hash: str) -> None:
    await session.execute(
        update(User).where(User.id == user_id).values(password_hash=password_hash)
    )


# ── Sessions ──────────────────────────────────────────────────


async def insert_session(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    token_hash: bytes,
    lifetime: timedelta,
    ip_address: IPv4Address | IPv6Address | None,
    user_agent: str | None,
) -> None:
    session.add(
        UserSession(
            user_id=user_id,
            token_hash=token_hash,
            expires_at=func.now() + lifetime,
            ip_address=ip_address,
            user_agent=user_agent[:USER_AGENT_MAX_LENGTH] if user_agent else None,
        )
    )
    await session.flush()


async def revoke_session(session: AsyncSession, token_hash: bytes) -> None:
    """Idempotent: an unknown or already revoked token changes nothing."""
    await session.execute(
        update(UserSession)
        .where(UserSession.token_hash == token_hash, UserSession.revoked_at.is_(None))
        .values(revoked_at=func.now())
    )


async def revoke_all_sessions(session: AsyncSession, user_id: uuid.UUID) -> None:
    await session.execute(
        update(UserSession)
        .where(UserSession.user_id == user_id, UserSession.revoked_at.is_(None))
        .values(revoked_at=func.now())
    )


@dataclass(frozen=True, slots=True)
class ActiveSession:
    session_id: uuid.UUID
    user: User
    needs_touch: bool  # last_seen_at is older than LAST_SEEN_RESOLUTION (database clock)


async def find_active_session(
    session: AsyncSession, token_hash: bytes, *, idle_timeout: timedelta
) -> ActiveSession | None:
    """A session that is not revoked, within its absolute lifetime and idle timeout, and whose
    user is active with a verified address. Anything else is "no session"."""
    row = (
        await session.execute(
            select(
                UserSession.id,
                User,
                (UserSession.last_seen_at < func.now() - LAST_SEEN_RESOLUTION).label("stale"),
            )
            .join(User, User.id == UserSession.user_id)
            .where(
                UserSession.token_hash == token_hash,
                UserSession.revoked_at.is_(None),
                UserSession.expires_at > func.now(),
                UserSession.last_seen_at > func.now() - idle_timeout,
                User.is_active.is_(True),
                User.email_verified_at.is_not(None),
            )
            .execution_options(populate_existing=True)
        )
    ).one_or_none()
    if row is None:
        return None
    return ActiveSession(session_id=row[0], user=row[1], needs_touch=bool(row[2]))


async def touch_session(session: AsyncSession, session_id: uuid.UUID) -> None:
    """Record activity, at most once per :data:`LAST_SEEN_RESOLUTION`."""
    await session.execute(
        update(UserSession)
        .where(
            UserSession.id == session_id,
            UserSession.last_seen_at < func.now() - LAST_SEEN_RESOLUTION,
        )
        .values(last_seen_at=func.now())
    )
