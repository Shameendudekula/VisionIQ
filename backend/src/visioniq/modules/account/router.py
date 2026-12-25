"""Owner-only settings, session management and transactional audit history."""

import uuid
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Response, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert

from visioniq.api.deps import DbSessionDep
from visioniq.core.errors import NotFoundError
from visioniq.core.logging import get_logger
from visioniq.core.security.cookies import no_store
from visioniq.modules.account.audit import record
from visioniq.modules.account.models import AuditEvent, UserPreferences
from visioniq.modules.analysis.models import AnalysisJob, AnomalyProfile
from visioniq.modules.identity.dependencies import AuthDep, CurrentUserDep, CurrentWorkspaceDep
from visioniq.modules.identity.models import UserSession
from visioniq.modules.identity.recovery import Password, remove_account
from visioniq.modules.media.dependencies import MediaResourcesDep
from visioniq.modules.media.models import MediaAsset

logger = get_logger(__name__)

router = APIRouter(prefix="/account", tags=["account"])


# ── preferences ───────────────────────────────────────────────


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid")

    theme: Literal["dark", "light", "system"] = "system"
    notify_job_finished: bool = True
    notify_job_failed: bool = True
    default_confidence: Annotated[float, Field(ge=0.05, le=0.95)] = 0.5


@router.get("/preferences", summary="Theme, notifications and analysis defaults")
async def read_preferences(
    response: Response, scope: CurrentWorkspaceDep, session: DbSessionDep
) -> Preferences:
    no_store(response)
    row = await session.get(UserPreferences, scope.user_id)
    if row is None:
        return Preferences()
    return Preferences(
        theme=row.theme,
        notify_job_finished=row.notify_job_finished,
        notify_job_failed=row.notify_job_failed,
        default_confidence=row.default_confidence,
    )


@router.put("/preferences", summary="Save preferences")
async def save_preferences(
    body: Preferences, response: Response, scope: CurrentWorkspaceDep, session: DbSessionDep
) -> Preferences:
    no_store(response)
    values = body.model_dump()
    await session.execute(
        insert(UserPreferences)
        .values(user_id=scope.user_id, **values)
        .on_conflict_do_update(
            index_elements=[UserPreferences.user_id], set_={**values, "updated_at": func.now()}
        )
    )
    await session.commit()
    return body


# ── sessions ──────────────────────────────────────────────────


class SessionItem(BaseModel):
    id: uuid.UUID
    current: bool
    created_at: datetime
    last_seen_at: datetime
    expires_at: datetime
    browser: str = Field(description="A short description derived from the user agent.")


class SessionList(BaseModel):
    items: list[SessionItem]


def describe_agent(agent: str | None) -> str:
    """A coarse, display-only browser and platform name (never the raw header)."""
    if not agent:
        return "Unknown browser"
    text = agent.lower()
    browser = next(
        (
            name
            for key, name in (
                ("edg/", "Edge"),
                ("opr/", "Opera"),
                ("firefox/", "Firefox"),
                ("chrome/", "Chrome"),
                ("safari/", "Safari"),
                ("curl/", "curl"),
                ("python", "Script"),
            )
            if key in text
        ),
        "Browser",
    )
    platform = next(
        (
            name
            for key, name in (
                ("iphone", "iPhone"),
                ("ipad", "iPad"),
                ("android", "Android"),
                ("mac os", "macOS"),
                ("windows", "Windows"),
                ("linux", "Linux"),
            )
            if key in text
        ),
        None,
    )
    return f"{browser} on {platform}" if platform else browser


def _active(user_id: uuid.UUID) -> list[object]:
    return [
        UserSession.user_id == user_id,
        UserSession.revoked_at.is_(None),
        UserSession.expires_at > func.now(),
    ]


@router.get("/sessions", summary="Signed-in sessions")
async def list_sessions(
    response: Response, current: CurrentUserDep, session: DbSessionDep
) -> SessionList:
    no_store(response)
    rows = await session.scalars(
        select(UserSession)
        .where(*_active(current.user.id))  # type: ignore[arg-type]
        .order_by(UserSession.last_seen_at.desc())
        .limit(100)
    )
    return SessionList(
        items=[
            SessionItem(
                id=row.id,
                current=row.token_hash == current.session_token_hash,
                created_at=row.created_at,
                last_seen_at=row.last_seen_at,
                expires_at=row.expires_at,
                browser=describe_agent(row.user_agent),
            )
            for row in rows
        ]
    )


@router.delete(
    "/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Sign out a session"
)
async def revoke_session(
    session_id: str, current: CurrentUserDep, session: DbSessionDep
) -> Response:
    """Another session of this user (use sign-out for the current one). 404 otherwise."""
    try:
        parsed = uuid.UUID(session_id)
    except ValueError:
        raise NotFoundError from None
    revoked = await session.scalar(
        update(UserSession)
        .where(
            UserSession.id == parsed,
            UserSession.token_hash != current.session_token_hash,
            *_active(current.user.id),  # type: ignore[arg-type]
        )
        .values(revoked_at=func.now())
        .returning(UserSession.id)
    )
    if revoked is None:
        await session.rollback()
        raise NotFoundError
    record(session, "session_revoked", current.user.id)
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


class RevokedCount(BaseModel):
    revoked: int


@router.post("/sessions/revoke-others", summary="Sign out every other session")
async def revoke_other_sessions(
    response: Response, current: CurrentUserDep, session: DbSessionDep
) -> RevokedCount:
    no_store(response)
    result = await session.execute(
        update(UserSession)
        .where(
            UserSession.token_hash != current.session_token_hash,
            *_active(current.user.id),  # type: ignore[arg-type]
        )
        .values(revoked_at=func.now())
        .returning(UserSession.id)
    )
    count = len(result.all())
    record(session, "sessions_revoked", current.user.id, count=count)
    await session.commit()
    return RevokedCount(revoked=count)


# ── security log ──────────────────────────────────────────────


class AuditItem(BaseModel):
    event: str
    created_at: datetime
    details: dict[str, object]


class AuditList(BaseModel):
    items: list[AuditItem]


@router.get("/audit", summary="Recent security events of this account")
async def list_audit(
    response: Response, current: CurrentUserDep, session: DbSessionDep
) -> AuditList:
    no_store(response)
    rows = await session.scalars(
        select(AuditEvent)
        .where(AuditEvent.user_id == current.user.id)
        .order_by(AuditEvent.created_at.desc(), AuditEvent.id.desc())
        .limit(50)
    )
    return AuditList(
        items=[AuditItem(event=r.event, created_at=r.created_at, details=r.details) for r in rows]
    )


# ── storage ───────────────────────────────────────────────────


class StorageUsage(BaseModel):
    images: int
    videos: int
    media_bytes: int
    artifacts: int
    artifact_bytes: int
    analyses: int
    profiles: int
    max_image_bytes: int
    max_video_bytes: int


@router.get("/storage", summary="What this workspace stores")
async def storage_usage(
    response: Response, scope: CurrentWorkspaceDep, session: DbSessionDep, media: MediaResourcesDep
) -> StorageUsage:
    no_store(response)

    images, videos, size = (
        await session.execute(
            select(
                func.count().filter(MediaAsset.duration.is_(None)),
                func.count().filter(MediaAsset.duration.is_not(None)),
                func.coalesce(func.sum(MediaAsset.size_bytes), 0),
            ).where(scope.where(MediaAsset.workspace_id))
        )
    ).one()
    jobs, artifacts, volume = (
        await session.execute(
            select(
                func.count(),
                func.count(AnalysisJob.artifact),
                func.coalesce(func.sum(func.octet_length(AnalysisJob.artifact)), 0),
            ).where(scope.where(AnalysisJob.workspace_id))
        )
    ).one()
    return StorageUsage(
        images=images,
        videos=videos,
        media_bytes=size,
        artifacts=artifacts,
        artifact_bytes=volume,
        analyses=jobs,
        profiles=await session.scalar(
            select(func.count())
            .select_from(AnomalyProfile)
            .where(scope.where(AnomalyProfile.workspace_id))
        )
        or 0,
        max_image_bytes=media.max_image_bytes,
        max_video_bytes=media.max_video_bytes,
    )


class ConfirmDeletion(Password):
    confirm: Literal["DELETE"]


@router.post("/delete", status_code=204)
async def delete_account(
    body: ConfirmDeletion,
    user: CurrentUserDep,
    db: DbSessionDep,
    auth: AuthDep,
    media: MediaResourcesDep,
) -> Response:
    return await remove_account(body, user, db, auth, media)
