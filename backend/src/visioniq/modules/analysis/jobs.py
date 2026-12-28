import math
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field
from redis.exceptions import RedisError
from sqlalchemy import String, cast, func, or_, select
from sqlalchemy.orm import undefer

from visioniq.api.deps import DbSessionDep as DB
from visioniq.api.deps import ResourcesDep, SettingsDep
from visioniq.core.errors import AppError
from visioniq.core.limits import (
    InferencePausedError,
    check_job_capacity,
    check_runtime_allowance,
)
from visioniq.ml.catalogue import DET, TASKS, available
from visioniq.modules.analysis.dependencies import AnalysisServiceDep
from visioniq.modules.analysis.models import AnalysisJob as Job
from visioniq.modules.analysis.states import UNFINISHED
from visioniq.modules.identity.dependencies import CurrentWorkspaceDep as Scope
from visioniq.modules.identity.models import Workspace
from visioniq.modules.media.models import MediaAsset as Media
from visioniq.modules.model_catalog.status import availability, read_reports, report_options


class ModelOfflineError(AppError):
    status_code = 503
    code = "model_offline"
    message = "No job worker can currently serve this model."


Json = dict[str, Any]
router = APIRouter(tags=["workspace"])
states = {"queued": "pending", "succeeded": "completed", "cancelling": "running"}


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: Literal[
        "detection",
        "classification",
        "segmentation",
        "anomaly",
        "video",
        "tracking",
        "benchmark",
        "comparison",
    ]
    model_name: str = Field(min_length=2, max_length=100)
    threshold: float = Field(default=0.5, ge=0, le=1)
    top_k: int = Field(default=5, ge=1, le=20)
    iterations: int = Field(default=10, ge=1, le=50)
    warmup: int = Field(default=1, ge=1, le=5)
    compare: str | None = None


def calibration(scores: list[float]) -> dict[str, Any]:
    """Empirical upper bound of a user-selected normal reference set."""
    if len(scores) < 5:
        raise HTTPException(422, "Choose at least five normal reference images")
    ordered = sorted(scores)
    p95 = ordered[math.ceil(0.95 * len(scores)) - 1]
    if p95 >= 1:
        raise HTTPException(422, "Scores saturate at one. Use the other contrast method.")
    return {
        "threshold": min(1.0, (math.floor(p95 * 100) + 1) / 100),
        "p95": p95,
        "count": len(scores),
    }


@router.post("/calibration")
async def calibrate(ids: list[UUID], method: str, db: DB, scope: Scope) -> Json:
    if TASKS.get(method) != "anomaly" or not 5 <= len(set(ids)) <= 100 or len(ids) > 100:
        raise HTTPException(422, "Choose 5 to 100 reference results")
    scores = (
        await db.execute(
            select(Media.sha256, Job.result["score"].as_float())
            .join(Media, Media.id == Job.media_asset_id)
            .where(
                Media.workspace_id == scope.workspace_id,
                Job.id.in_(ids),
                Job.workspace_id == scope.workspace_id,
                Job.model_key == method,
                Job.task == "anomaly",
                Job.status == "succeeded",
            )
        )
    ).all()
    if len({s[0] for s in scores}) != len(ids):
        raise HTTPException(422, "Select distinct, accessible images from one contrast method")
    return calibration([float(s[1]) for s in scores])


def summary(j: Job) -> Json:
    return dict(
        id=j.id,
        profile_id=j.profile_id,
        profile_version=j.params.get("profile_version"),
        retry_of_id=j.retry_of_id,
        media_id=j.media_asset_id,
        task=j.task,
        model_name=j.model_key,
        status=states.get(j.status, j.status),
        state=j.status,
        options=j.params,
        threshold=j.params.get("threshold", 0.5),
        progress=j.progress,
        duration_ms=(j.timings or {}).get("total_ms"),
        error_message=j.error_code,
        created_at=j.created_at,
        annotated_available=bool(j.artifact_type),
        end_to_end_ms=(j.finished_at - j.created_at).total_seconds() * 1000
        if j.finished_at
        else None,
    )


@router.get("/jobs")
async def jobs(
    db: DB, scope: Scope, status: str = "", q: str = "", offset: int = 0, limit_rows: int = 25
) -> list[Json]:
    stmt = select(Job).where(Job.workspace_id == scope.workspace_id)
    if status:
        stmt = stmt.where(Job.status.in_([k for k, v in states.items() if v == status] + [status]))
    if q:
        value = q.strip().lstrip("#")[:100]
        stmt = stmt.where(
            or_(
                Job.task.icontains(value, autoescape=True),
                Job.model_key.icontains(value, autoescape=True),
                cast(Job.id, String).icontains(value, autoescape=True),
            )
        )
    return [
        summary(j)
        for j in await db.scalars(
            stmt.order_by(Job.created_at.desc(), Job.id.desc())
            .offset(max(0, offset))
            .limit(max(1, min(50, limit_rows)))
        )
    ]


@router.get("/dashboard")
async def dashboard(db: DB, scope: Scope, response: Response) -> Json:
    from visioniq.modules.dashboard.router import dashboard as overview

    rows = await db.execute(
        select(Job.task, Job.status, func.count())
        .where(Job.workspace_id == scope.workspace_id)
        .group_by(Job.task, Job.status)
    )
    stats: Json = dict(
        jobs_total=0, completed=0, failed=0, pending=0, running=0, cancelled=0, distribution={}
    )
    for task, state, n in rows:
        stats[states.get(state, state)] += n
        stats["jobs_total"] += n
        stats["distribution"][task] = stats["distribution"].get(task, 0) + n
    stats["images"] = await db.scalar(
        select(func.count(Media.id)).where(
            Media.workspace_id == scope.workspace_id, Media.duration.is_(None)
        )
    )
    stats["mean_ms"] = await db.scalar(
        select(func.avg(Job.timings["total_ms"].as_float())).where(
            Job.workspace_id == scope.workspace_id, Job.status == "succeeded"
        )
    )
    stats["recent_jobs"] = await jobs(db, scope, limit_rows=8)
    stats.update((await overview(response, scope, db)).model_dump())
    return stats


@router.post("/media/images/{media_id}/analyze", status_code=202)
async def analyze(
    media_id: UUID,
    data: AnalyzeRequest,
    db: DB,
    scope: Scope,
    settings: SettingsDep,
    resources: ResourcesDep,
) -> Json:
    return await enqueue(media_id, data, db, scope, settings, resources, None)


async def enqueue(
    media_id: UUID,
    data: AnalyzeRequest,
    db: DB,
    scope: Scope,
    settings: SettingsDep,
    resources: ResourcesDep,
    retry_of_id: UUID | None,
) -> Json:
    task, key = data.task, data.model_name
    if (
        key not in TASKS
        or (task in {"video", "tracking"} and key != DET)
        or task not in {TASKS[key], "video", "tracking", "comparison", "benchmark"}
    ):
        raise HTTPException(400, "Incompatible model")
    if data.compare or task == "comparison":
        if (
            task not in {"comparison", "benchmark"}
            or not data.compare
            or data.compare == key
            or TASKS.get(data.compare) != TASKS[key]
        ):
            raise HTTPException(400, "Select distinct compatible models")
    if settings.inference_paused:  # before the model checks: say why, not "offline"
        raise InferencePausedError
    await check_runtime_allowance(resources.redis, settings)
    if TASKS[key] in {"detection", "classification"}:
        try:
            reports = await read_reports(resources.redis, **report_options(settings))
        except RedisError:
            raise ModelOfflineError from None
        if not availability(key, reports).available or (
            data.compare and not availability(data.compare, reports).available
        ):
            raise ModelOfflineError
    if not available(key) or (data.compare and not available(data.compare)):
        raise HTTPException(409, "Checkpoint missing or invalid. Check Model Lab.")

    wid = scope.workspace_id
    await db.scalar(select(Workspace.id).where(Workspace.id == wid).with_for_update())
    asset = await db.scalar(
        select(Media).where(Media.id == media_id, Media.workspace_id == wid).with_for_update()
    )
    if not asset:
        raise HTTPException(404)
    if asset.content_type.startswith("video/"):
        raise HTTPException(422, "Submit browser-sampled frames for analysis")
    if bool(asset.duration) != (task in {"video", "tracking"}):
        raise HTTPException(400, "Incompatible input")
    active = (
        await db.scalar(
            select(func.count(Job.id)).where(Job.workspace_id == wid, Job.status.in_(UNFINISHED))
        )
        or 0
    )
    if active >= settings.max_active_jobs_per_workspace:
        raise HTTPException(429, "Wait or cancel an active job")
    await check_job_capacity(db, settings)
    job = Job(
        workspace_id=wid,
        retry_of_id=retry_of_id,
        media_asset_id=media_id,
        task=task,
        model_key=key,
        status="queued",
        params=data.model_dump(),
    )
    db.add(job)
    await db.commit()
    return summary(job)


async def find(db: DB, scope: Scope, jid: UUID) -> Job:
    job = await db.scalar(
        select(Job)
        .options(undefer(Job.result))
        .where(Job.id == jid, Job.workspace_id == scope.workspace_id)
    )
    if not job:
        raise HTTPException(404)
    return job


@router.get("/jobs/{jid}")
async def detail(jid: UUID, scope: Scope, db: DB) -> Json:
    job = await find(db, scope, jid)
    return dict(**summary(job), result=job.result or job.summary)


@router.post("/jobs/{jid}/cancel")
async def cancel(jid: UUID, scope: Scope, service: AnalysisServiceDep) -> Json:
    return summary(await service.cancel(scope, str(jid)))


@router.post("/jobs/{jid}/retry", status_code=202)
async def retry(
    jid: UUID, scope: Scope, db: DB, settings: SettingsDep, resources: ResourcesDep
) -> Json:
    old = await find(db, scope, jid)
    if old.profile_id is not None:
        raise HTTPException(409, "Use the profile to submit again")
    if old.status not in {"failed", "cancelled"} or old.model_key not in TASKS:
        raise HTTPException(409, "Cannot retry this job")
    return await enqueue(
        old.media_asset_id,
        AnalyzeRequest.model_validate(old.params),
        db,
        scope,
        settings,
        resources,
        old.id,
    )


@router.get("/jobs/{jid}/annotated")
async def annotated(jid: UUID, scope: Scope, db: DB, download: bool = True) -> Response:
    row = (
        await db.execute(
            select(Job.artifact, Job.artifact_type).where(
                Job.workspace_id == scope.workspace_id, Job.id == jid
            )
        )
    ).one_or_none()
    if not row or not row.artifact:
        raise HTTPException(404)
    ext = "gif" if row.artifact_type == "image/gif" else "png"
    headers = {"Cache-Control": "private, no-store"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="analysis-{jid}.{ext}"'
    return Response(row.artifact, media_type=row.artifact_type, headers=headers)
