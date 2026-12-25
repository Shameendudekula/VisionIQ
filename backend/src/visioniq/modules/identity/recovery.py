"""Recovery uses the existing outbox. A pending reset is bound to a pre-existing user."""

import asyncio
import time
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Response
from pydantic import BaseModel, ConfigDict
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from visioniq.api.deps import DbSessionDep, SettingsDep
from visioniq.core.logging import get_logger
from visioniq.core.security.opaque_tokens import token_hash_from_value
from visioniq.modules.account.audit import record
from visioniq.modules.identity import repository as repo
from visioniq.modules.identity.admission import EmailRequestKind
from visioniq.modules.identity.dependencies import (
    AuthDep,
    ClientAddressDep,
    CurrentUserDep,
    IdentityServiceDep,
)
from visioniq.modules.identity.errors import (
    CurrentPasswordIncorrectError,
    VerificationTokenInvalidError,
)
from visioniq.modules.identity.models import PendingRegistration as Pending
from visioniq.modules.identity.models import User, UserSession, Workspace
from visioniq.modules.identity.router import _respond_no_sooner_than
from visioniq.modules.identity.schemas import EmailRequest, NewPassword
from visioniq.modules.media.dependencies import MediaResourcesDep
from visioniq.modules.media.models import MediaAsset
from visioniq.modules.notifications.outbox import cancel_active_events, queue_verification_email
from visioniq.storage.base import StorageError
from visioniq.storage.keys import workspace_prefix

router = APIRouter(prefix="/auth", tags=["account recovery"])


class Password(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str


class Reset(Password):
    password: NewPassword
    token: str


async def clear_reset(db: AsyncSession, uid: UUID) -> None:
    rid = await db.scalar(select(Pending.id).where(Pending.reset_user_id == uid).with_for_update())
    if rid:
        await db.execute(cancel_active_events(rid))
        await repo.delete_registration(db, rid)


@router.post("/forgot", status_code=202)
async def forgot(
    body: EmailRequest, db: DbSessionDep, auth: AuthDep, client: ClientAddressDep
) -> dict[str, str]:
    start = time.monotonic()
    await auth.admission.admit_email_request(
        EmailRequestKind.RESEND, email=body.email, client=client
    )
    async with db.begin():
        pending = await repo.lock_registration_by_email(db, body.email)
        user = await repo.get_user_by_email(db, body.email)
        if user and user.is_active and user.email_verified_at:
            if pending is None:
                rid = await repo.insert_registration(db, body.email)
                if rid:
                    await db.execute(
                        update(Pending).where(Pending.id == rid).values(reset_user_id=user.id)
                    )
                    await queue_verification_email(db, rid)
            elif pending.reset_user_id == user.id:
                await repo.refresh_registration(db, pending.id)
                await queue_verification_email(db, pending.id)
    await _respond_no_sooner_than(start)
    return {"message": "Check your inbox if the account is eligible."}


@router.post("/reset")
async def reset(
    body: Reset,
    db: DbSessionDep,
    auth: AuthDep,
    client: ClientAddressDep,
    service: IdentityServiceDep,
) -> dict[str, str]:
    async with auth.admission.verification(client=client) as attempt:
        digest = token_hash_from_value(body.token)
        if digest is None:
            raise VerificationTokenInvalidError
        await service.check_verification_token(digest)
        hashed = await attempt.hash_password(body.password)
        async with db.begin():
            state = await repo.token_state(db, digest)
            if not state:
                raise VerificationTokenInvalidError
            row = await repo.lock_registration(db, state.registration_id)
            check = await repo.token_state(db, digest)
            if (
                not row
                or not row.reset_user_id
                or not check
                or check.expired
                or check.registration_id != row.id
            ):
                raise VerificationTokenInvalidError
            user = await repo.lock_user(db, row.reset_user_id)
            if (
                not user
                or not user.is_active
                or not user.email_verified_at
                or user.email != row.email
            ):
                raise VerificationTokenInvalidError
            await repo.set_password_hash(db, user.id, hashed)
            await repo.revoke_all_sessions(db, user.id)
            record(db, "password_reset_completed", user.id)
            await clear_reset(db, user.id)
    return {"message": "Password updated. Sign in again."}


@router.get("/sessions")
async def sessions(
    user: CurrentUserDep, db: DbSessionDep, settings: SettingsDep
) -> list[dict[str, Any]]:
    rows = await db.scalars(
        select(UserSession).where(
            UserSession.user_id == user.user.id,
            UserSession.revoked_at.is_(None),
            UserSession.expires_at > func.now(),
            UserSession.last_seen_at > func.now() - settings.session_idle_timeout,
        )
    )
    return [
        dict(
            id=s.id,
            expires=s.expires_at,
            last_seen=s.last_seen_at,
            current=s.token_hash == user.session_token_hash,
        )
        for s in rows
    ]


@router.delete("/sessions/{sid}", status_code=204)
async def revoke(sid: UUID, user: CurrentUserDep, db: DbSessionDep) -> Response:
    async with db.begin():
        await db.execute(
            update(UserSession)
            .where(
                UserSession.id == sid,
                UserSession.user_id == user.user.id,
                UserSession.revoked_at.is_(None),
            )
            .values(revoked_at=func.now())
        )
    return Response(status_code=204)


@router.delete("/me", status_code=204)
async def remove_account(
    body: Password, user: CurrentUserDep, db: DbSessionDep, auth: AuthDep, media: MediaResourcesDep
) -> Response:
    uid = user.user.id
    original = user.user.password_hash
    async with auth.admission.password_change(user_id=uid) as attempt:
        if not await attempt.verify_current(original, body.password):
            raise CurrentPasswordIncorrectError
        async with db.begin():
            await clear_reset(db, uid)
            current = await repo.lock_user(db, uid)
            if not current or current.password_hash != original or not current.is_active:
                raise CurrentPasswordIncorrectError
            ids = list(
                await db.scalars(
                    select(Workspace.id).where(Workspace.owner_id == uid).with_for_update()
                )
            )
            await db.execute(delete(MediaAsset).where(MediaAsset.workspace_id.in_(ids)))
            await db.execute(delete(Workspace).where(Workspace.owner_id == uid))
            await db.execute(delete(User).where(User.id == uid))
            record(db, "account_deleted", None)
        attempt.succeeded()
    for wid in ids:
        try:
            await asyncio.to_thread(media.storage.delete_prefix, workspace_prefix(wid))
        except StorageError:
            get_logger(__name__).warning("account_storage_cleanup_deferred")
    from visioniq.core.security.cookies import clear_session_cookies

    response = Response(status_code=204)
    clear_session_cookies(response, auth.cookie_policy)
    return response
