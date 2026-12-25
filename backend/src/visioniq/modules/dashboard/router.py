"""``/api/v1/dashboard`` and ``/api/v1/notifications`` (docs/api-reference.md#dashboard).

Every number is counted from this workspace's rows at request time; nothing is cached or
estimated. Notifications are the workspace's finished analyses since the user last marked them
seen, filtered by the user's notification preferences.
"""

import uuid
from datetime import datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Query, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import Date, Integer, cast, func, select, true
from sqlalchemy.dialects.postgresql import insert

from visioniq.api.deps import DbSessionDep
from visioniq.core.security.cookies import no_store
from visioniq.modules.account.models import UserPreferences
from visioniq.modules.analysis.models import AnalysisJob, AnomalyProfile
from visioniq.modules.analysis.schemas import AnalysisItem
from visioniq.modules.analysis.states import JobStatus
from visioniq.modules.identity.dependencies import CurrentWorkspaceDep
from visioniq.modules.media.models import MediaAsset
from visioniq.modules.performance.models import PerformanceMeasurement as Measurement

router = APIRouter(tags=["dashboard"])

ACTIVITY_DAYS = 14


class MediaCounts(BaseModel):
    images: int
    videos: int
    total_bytes: int


class JobCounts(BaseModel):
    total: int
    queued: int
    running: int
    succeeded: int
    failed: int
    cancelled: int
    by_task: dict[str, int]
    success_rate: float | None = Field(description="succeeded / finished, over all time.")


class DayActivity(BaseModel):
    day: str
    analyses: int
    succeeded: int
    failed: int


class LatencyFigures(BaseModel):
    runs_7d: int
    mean_latency_ms_7d: float | None
    p95_latency_ms_7d: float | None
    frames_7d: int


class Dashboard(BaseModel):
    media: MediaCounts
    analyses: JobCounts
    activity: list[DayActivity]
    latency: LatencyFigures
    profiles: dict[str, int]
    recent: list[AnalysisItem]
    top_classes: list[dict[str, Any]]


async def dashboard(
    response: Response, scope: CurrentWorkspaceDep, session: DbSessionDep
) -> Dashboard:
    no_store(response)
    media_row = (
        await session.execute(
            select(
                func.count().filter(MediaAsset.duration.is_(None)),
                func.count().filter(MediaAsset.duration.is_not(None)),
                func.coalesce(func.sum(MediaAsset.size_bytes), 0),
            ).where(scope.where(MediaAsset.workspace_id))
        )
    ).one()
    status_counts = dict(
        (
            await session.execute(
                select(AnalysisJob.status, func.count())
                .where(scope.where(AnalysisJob.workspace_id))
                .group_by(AnalysisJob.status)
            )
        ).all()
    )
    task_counts = dict(
        (
            await session.execute(
                select(AnalysisJob.task, func.count())
                .where(scope.where(AnalysisJob.workspace_id))
                .group_by(AnalysisJob.task)
            )
        ).all()
    )
    since = func.now() - timedelta(days=ACTIVITY_DAYS - 1)
    day = cast(func.date_trunc("day", AnalysisJob.created_at), Date).label("day")
    activity_rows = (
        await session.execute(
            select(
                day,
                func.count(),
                func.count().filter(AnalysisJob.status == JobStatus.SUCCEEDED.value),
                func.count().filter(AnalysisJob.status == JobStatus.FAILED.value),
            )
            .where(
                scope.where(AnalysisJob.workspace_id),
                AnalysisJob.created_at >= func.date_trunc("day", since),
            )
            .group_by(day)
            .order_by(day)
        )
    ).all()
    per_frame = Measurement.preprocess_ms + Measurement.inference_ms + Measurement.postprocess_ms
    latency = (
        await session.execute(
            select(
                func.count(),
                func.avg(per_frame),
                func.percentile_cont(0.95).within_group(per_frame),
                func.coalesce(func.sum(Measurement.frames), 0),
            ).where(
                scope.where(Measurement.workspace_id),
                Measurement.created_at >= func.now() - timedelta(days=7),
            )
        )
    ).one()
    recent_rows = (
        await session.execute(
            select(AnalysisJob, MediaAsset.display_name, MediaAsset.content_type)
            .outerjoin(MediaAsset, MediaAsset.id == AnalysisJob.media_asset_id)
            .where(scope.where(AnalysisJob.workspace_id))
            .order_by(AnalysisJob.created_at.desc(), AnalysisJob.id.desc())
            .limit(6)
        )
    ).all()
    # Most frequent detected classes over the last 30 days of succeeded detection analyses.
    classes = func.jsonb_each_text(AnalysisJob.summary["classes"]).table_valued("key", "value")
    count = func.sum(cast(classes.c.value, Integer))
    top = (
        await session.execute(
            select(classes.c.key.label("label"), count.label("count"))
            .select_from(AnalysisJob)
            .join(classes, true())
            .where(
                scope.where(AnalysisJob.workspace_id),
                AnalysisJob.task.in_(["detection", "video"]),
                AnalysisJob.status == JobStatus.SUCCEEDED.value,
                AnalysisJob.created_at >= func.now() - timedelta(days=30),
                func.jsonb_typeof(AnalysisJob.summary["classes"]) == "object",
            )
            .group_by(classes.c.key)
            .order_by(count.desc())
            .limit(8)
        )
    ).all()
    finished = sum(
        int(status_counts.get(s, 0))
        for s in (JobStatus.SUCCEEDED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value)
    )
    succeeded = int(status_counts.get(JobStatus.SUCCEEDED.value, 0))
    profile_counts = await session.execute(
        select(AnalysisJob.status, func.count())
        .select_from(AnomalyProfile)
        .outerjoin(AnalysisJob, AnalysisJob.id == AnomalyProfile.latest_fit)
        .where(scope.where(AnomalyProfile.workspace_id))
        .group_by(AnalysisJob.status)
    )
    profile_stats: dict[str, int] = {}
    for state, num in profile_counts:
        group = (
            "ready"
            if state == "succeeded"
            else "building"
            if state in ("queued", "running", "cancelling")
            else "failed"
        )
        profile_stats[group] = profile_stats.get(group, 0) + num
    return Dashboard(
        media=MediaCounts(
            images=int(media_row[0]), videos=int(media_row[1]), total_bytes=int(media_row[2])
        ),
        analyses=JobCounts(
            total=sum(int(v) for v in status_counts.values()),
            queued=int(status_counts.get(JobStatus.QUEUED.value, 0)),
            running=int(status_counts.get(JobStatus.RUNNING.value, 0))
            + int(status_counts.get(JobStatus.CANCELLING.value, 0)),
            succeeded=succeeded,
            failed=int(status_counts.get(JobStatus.FAILED.value, 0)),
            cancelled=int(status_counts.get(JobStatus.CANCELLED.value, 0)),
            by_task={str(k): int(v) for k, v in task_counts.items()},
            success_rate=succeeded / finished if finished else None,
        ),
        activity=[
            DayActivity(day=r[0].isoformat(), analyses=r[1], succeeded=r[2], failed=r[3])
            for r in activity_rows
        ],
        latency=LatencyFigures(
            runs_7d=int(latency[0]),
            mean_latency_ms_7d=float(latency[1]) if latency[1] is not None else None,
            p95_latency_ms_7d=float(latency[2]) if latency[2] is not None else None,
            frames_7d=int(latency[3]),
        ),
        profiles=profile_stats,
        recent=[AnalysisItem.of(job) for job, _, _ in recent_rows],
        top_classes=[{"label": r[0], "count": int(r[1])} for r in top],
    )


# ── notifications ────────────────────────────────────────────


class NotificationItem(BaseModel):
    id: uuid.UUID
    task: str
    status: str
    error_code: str | None
    media_name: str | None
    finished_at: datetime
    unread: bool


class NotificationList(BaseModel):
    items: list[NotificationItem]
    unread: int
    seen_at: datetime | None


@router.get("/notifications", summary="Recently finished analyses")
async def notifications(
    response: Response,
    scope: CurrentWorkspaceDep,
    session: DbSessionDep,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> NotificationList:
    no_store(response)
    prefs = await session.get(UserPreferences, scope.user_id)
    wanted = []
    if prefs is None or prefs.notify_job_finished:
        wanted += [JobStatus.SUCCEEDED.value, JobStatus.CANCELLED.value]
    if prefs is None or prefs.notify_job_failed:
        wanted.append(JobStatus.FAILED.value)
    seen = prefs.notifications_seen_at if prefs is not None else None
    if not wanted:
        return NotificationList(items=[], unread=0, seen_at=seen)
    base = [
        scope.where(AnalysisJob.workspace_id),
        AnalysisJob.status.in_(wanted),
        AnalysisJob.finished_at.is_not(None),
        AnalysisJob.finished_at >= func.now() - timedelta(days=30),
    ]
    rows = (
        await session.execute(
            select(AnalysisJob, MediaAsset.display_name)
            .outerjoin(MediaAsset, MediaAsset.id == AnalysisJob.media_asset_id)
            .where(*base)
            .order_by(AnalysisJob.finished_at.desc())
            .limit(limit)
        )
    ).all()
    unread_condition = AnalysisJob.finished_at > seen if seen is not None else true()
    unread = await session.scalar(
        select(func.count()).select_from(AnalysisJob).where(*base, unread_condition)
    )
    return NotificationList(
        items=[
            NotificationItem(
                id=job.id,
                task=job.task,
                status=job.status,
                error_code=job.error_code,
                media_name=name,
                finished_at=job.finished_at,
                unread=seen is None or job.finished_at > seen,
            )
            for job, name in rows
            if job.finished_at is not None
        ],
        unread=int(unread or 0),
        seen_at=seen,
    )


@router.post(
    "/notifications/seen", status_code=status.HTTP_204_NO_CONTENT, summary="Mark all as read"
)
async def mark_seen(scope: CurrentWorkspaceDep, session: DbSessionDep) -> Response:
    await session.execute(
        insert(UserPreferences)
        .values(user_id=scope.user_id, notifications_seen_at=func.now())
        .on_conflict_do_update(
            index_elements=[UserPreferences.user_id],
            set_={"notifications_seen_at": func.now(), "updated_at": func.now()},
        )
    )
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
