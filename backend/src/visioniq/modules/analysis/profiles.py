"""A profile is a normal reference set and a measured contrast threshold."""

from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints
from redis.exceptions import RedisError
from sqlalchemy import func, select
from sqlalchemy.orm import undefer

from visioniq.api.deps import DbSessionDep as DB
from visioniq.api.deps import ResourcesDep, SettingsDep
from visioniq.core.errors import AppError, NotFoundError
from visioniq.core.limits import (
    InferencePausedError,
    check_job_capacity,
    check_runtime_allowance,
)
from visioniq.modules.analysis.jobs import ModelOfflineError
from visioniq.modules.analysis.models import AnalysisJob as Job
from visioniq.modules.analysis.models import AnomalyProfile as Profile
from visioniq.modules.analysis.models import CalibrationVersion as Version
from visioniq.modules.analysis.schemas import AnalysisItem
from visioniq.modules.analysis.states import UNFINISHED
from visioniq.modules.identity.dependencies import CurrentWorkspaceDep as Scope
from visioniq.modules.identity.models import Workspace
from visioniq.modules.media.models import MediaAsset
from visioniq.modules.model_catalog.status import availability, read_reports, report_options

router = APIRouter(prefix="/anomaly-profiles", tags=["contrast profiles"])
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
References = Annotated[list[UUID], Field(min_length=5, max_length=32)]
Json = dict[str, Any]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Create(Input):
    name: Name
    media_ids: References
    model_key: Literal["local-contrast", "global-contrast"] = "local-contrast"


class Refitting(Input):
    media_ids: References | None = None


class Patch(Input):
    name: Name | None = None
    threshold: float | None = Field(default=None, gt=0, le=1)


class Analyze(Input):
    model_key: Literal["local-contrast", "global-contrast"] | None = None
    media_id: UUID
    profile_id: UUID
    version: int | None = Field(default=None, ge=1)


class InvalidReferencesError(AppError):
    status_code = 422
    code = "reference_images_invalid"
    message = "Choose distinct images from this workspace."


class NameTakenError(AppError):
    status_code = 409
    code = "profile_name_taken"
    message = "This profile name is already in use."


class NotReadyError(AppError):
    status_code = 409
    code = "profile_not_ready"
    message = "Wait for successful calibration."


class ProfileBusyError(AppError):
    status_code = 409
    code = "profile_busy"
    message = "A fit is in progress."


async def owner(db: DB, scope: Scope) -> None:
    if not await db.scalar(select(Workspace.id).where(scope.where(Workspace.id)).with_for_update()):
        raise NotFoundError


async def get(db: DB, scope: Scope, pid: UUID) -> Profile:
    p = await db.scalar(select(Profile).where(scope.where(Profile.workspace_id), Profile.id == pid))
    if p is None:
        raise NotFoundError
    return p


async def ensure_capacity(
    db: DB, scope: Scope, resources: ResourcesDep, settings: SettingsDep, key: str
) -> None:
    if settings.inference_paused:  # before the model checks: say why, not "offline"
        raise InferencePausedError
    await check_runtime_allowance(resources.redis, settings)
    try:
        reports = await read_reports(resources.redis, **report_options(settings))
    except RedisError:
        raise ModelOfflineError from None
    if not availability(key, reports).available:
        raise ModelOfflineError
    n = await db.scalar(
        select(func.count(Job.id)).where(scope.where(Job.workspace_id), Job.status.in_(UNFINISHED))
    )
    if (n or 0) >= settings.max_active_jobs_per_workspace:
        raise HTTPException(429)
    await check_job_capacity(db, settings)


async def describe(db: DB, p: Profile, *, details: bool = True) -> Json:
    job = await db.scalar(
        select(Job).where(
            Job.id == p.latest_fit, Job.profile_id == p.id, Job.workspace_id == p.workspace_id
        )
    )
    stage = job.status if job else "failed"
    ready = stage == "succeeded"
    threshold = p.threshold
    if ready and threshold is None and job and job.summary:
        threshold = job.summary["threshold"]
    count = await db.scalar(
        select(func.count(Job.id)).where(
            Job.workspace_id == p.workspace_id, Job.profile_id == p.id, Job.task == "anomaly"
        )
    )
    return dict(
        version=await current_number(db, p),
        statistics=(job.summary or {}).get("statistics") if job and ready else None,
        id=p.id,
        name=p.name,
        model_key=p.model_key,
        threshold=threshold if ready else None,
        status="ready" if ready else "building" if stage in UNFINISHED else "failed",
        image_count=len(p.media_ids),
        image_ids=p.media_ids if details else None,
        latest_fit=dict(id=p.latest_fit, status=stage),
        analyses=count,
    )


async def check_name(db: DB, scope: Scope, name: str, exclude: UUID) -> None:
    if await db.scalar(
        select(Profile.id).where(
            scope.where(Profile.workspace_id), Profile.name == name, Profile.id != exclude
        )
    ):
        raise NameTakenError


async def schedule(db: DB, scope: Scope, p: Profile, ids: list[UUID]) -> Json:
    refs = list(
        await db.scalars(
            select(MediaAsset.id)
            .where(
                scope.where(MediaAsset.workspace_id),
                MediaAsset.id.in_(ids),
                MediaAsset.duration.is_(None),
            )
            .with_for_update()
        )
    )
    if len(refs) != len(ids):
        raise InvalidReferencesError
    number = 1 + await current_number(db, p)
    p.media_ids = [str(mid) for mid in ids]
    p.threshold = None
    p.latest_fit = uuid4()
    db.add(p)
    await db.flush()
    job = Job(
        id=p.latest_fit,
        profile_id=p.id,
        workspace_id=p.workspace_id,
        media_asset_id=ids[0],
        model_key=p.model_key,
        task="anomaly_fit",
        status="queued",
        params=dict(
            task="anomaly_fit",
            media_ids=p.media_ids,
            model_name=p.model_key,
            profile_version=number,
        ),
    )
    db.add(job)
    await db.flush()
    db.add(Version(profile_id=p.id, number=number, fit_id=job.id))
    await db.flush()
    result = dict(profile=await describe(db, p), job=AnalysisItem.of(job))
    await db.commit()
    return result


@router.get("")
async def listing(db: DB, scope: Scope) -> Json:
    profiles = await db.scalars(
        select(Profile).where(scope.where(Profile.workspace_id)).order_by(Profile.name).limit(100)
    )
    return dict(items=[await describe(db, p, details=False) for p in profiles])


@router.get("/{pid}")
async def detail(pid: UUID, scope: Scope, db: DB) -> Json:
    return await describe(db, await get(db, scope, pid))


@router.post("", status_code=202)
async def create(
    data: Create,
    db: DB,
    scope: Scope,
    resources: ResourcesDep,
    settings: SettingsDep,
    response: Response,
) -> Json:
    await owner(db, scope)
    await ensure_capacity(db, scope, resources, settings, data.model_key)
    pid = uuid4()
    await check_name(db, scope, data.name, pid)
    p = Profile(id=pid, workspace_id=scope.workspace_id, name=data.name, model_key=data.model_key)
    response.headers["Location"] = f"/api/v1/anomaly-profiles/{pid}"
    return await schedule(db, scope, p, data.media_ids)


@router.post("/{pid}/refit", status_code=202)
async def refit(
    pid: UUID, data: Refitting, db: DB, scope: Scope, resources: ResourcesDep, settings: SettingsDep
) -> Json:
    await owner(db, scope)
    p = await get(db, scope, pid)
    if (await describe(db, p))["status"] == "building":
        raise ProfileBusyError
    await ensure_capacity(db, scope, resources, settings, p.model_key)
    return await schedule(db, scope, p, data.media_ids or [UUID(v) for v in p.media_ids])


@router.patch("/{pid}")
async def change(pid: UUID, data: Patch, db: DB, scope: Scope) -> Json:
    await owner(db, scope)
    p = await get(db, scope, pid)
    if not data.name and data.threshold is None:
        raise HTTPException(422, "Enter a name or threshold")
    if data.name is not None:
        await check_name(db, scope, data.name, pid)
        p.name = data.name
    if data.threshold is not None:
        if (await describe(db, p))["status"] != "ready":
            raise NotReadyError
        p.threshold = data.threshold
        db.add(
            Version(
                profile_id=p.id,
                number=1 + await current_number(db, p),
                fit_id=p.latest_fit,
                override=data.threshold,
            )
        )
        await db.flush()
    result = await describe(db, p)
    await db.commit()
    return result


@router.delete("/{pid}", status_code=204)
async def remove(pid: UUID, db: DB, scope: Scope) -> Response:
    await owner(db, scope)
    await db.delete(await get(db, scope, pid))
    await db.commit()
    return Response(status_code=204)


@router.post("/analyze", status_code=202)
async def analyze(
    data: Analyze, db: DB, scope: Scope, resources: ResourcesDep, settings: SettingsDep
) -> AnalysisItem:
    await owner(db, scope)
    if data.model_key:
        await ensure_capacity(db, scope, resources, settings, data.model_key)
    p = await get(db, scope, data.profile_id)
    if data.model_key and p.model_key != data.model_key:
        raise HTTPException(422, "Profile does not use this method")
    if not data.model_key:
        await ensure_capacity(db, scope, resources, settings, p.model_key)
    view = await describe(db, p)
    if data.version is not None and data.version != view["version"]:
        raise HTTPException(409, "The profile changed. Reload before inspecting.")
    if view["status"] != "ready":
        raise NotReadyError
    if not await db.scalar(
        select(MediaAsset.id)
        .where(
            scope.where(MediaAsset.workspace_id),
            MediaAsset.id == data.media_id,
            MediaAsset.duration.is_(None),
        )
        .with_for_update()
    ):
        raise NotFoundError
    job = Job(
        workspace_id=p.workspace_id,
        media_asset_id=data.media_id,
        model_key=p.model_key,
        profile_id=p.id,
        task="anomaly",
        status="queued",
        params=dict(
            model_name=p.model_key,
            task="anomaly",
            threshold=view["threshold"],
            top_k=1,
            profile_version=view["version"],
            fit_id=str(p.latest_fit),
        ),
    )
    db.add(job)
    await db.flush()
    result = AnalysisItem.of(job)
    await db.commit()
    return result


async def current_number(db: DB, p: Profile) -> int:
    # All writers hold the workspace row lock until their transaction commits.
    return (
        await db.scalar(select(func.max(Version.number)).where(Version.profile_id == p.id))
    ) or 0


def inspection(job: Job) -> Json:
    result = job.result or {}
    return dict(
        id=job.id,
        media_id=job.media_asset_id,
        created_at=job.created_at,
        version=job.params.get("profile_version"),
        status=job.status,
        score=result.get("score"),
        threshold=job.params.get("threshold"),
        anomalous=result.get("anomalous"),
        fraction=result.get("fraction"),
        bounds=result.get("exceedance_bounds"),
    )


@router.get("/{pid}/history")
@router.get("/{pid}/export")
async def history(pid: UUID, scope: Scope, db: DB, response: Response, request: Request) -> Json:
    p = await get(db, scope, pid)
    rows = await db.execute(
        select(Version, Job)
        .join(Job, Job.id == Version.fit_id)
        .options(undefer(Job.result))
        .where(
            Version.profile_id == pid,
            Job.profile_id == pid,
            scope.where(Job.workspace_id),
            Job.task == "anomaly_fit",
        )
        .order_by(Version.number.desc())
    )
    versions = []
    for revision, job in rows:
        result = job.result or {}
        versions.append(
            dict(
                version=revision.number,
                fit=job.id,
                created_at=revision.created_at,
                status=job.status,
                reason="threshold" if revision.override is not None else "fit",
                references=job.params.get("media_ids"),
                scores=result.get("scores"),
                statistics=result.get("statistics"),
                calibration=result.get("calibration"),
                p95=result.get("p95"),
                threshold=revision.override
                if revision.override is not None
                else result.get("threshold"),
            )
        )
    inspections = await db.scalars(
        select(Job)
        .options(undefer(Job.result))
        .where(Job.profile_id == pid, scope.where(Job.workspace_id), Job.task == "anomaly")
        .order_by(Job.created_at.desc())
    )
    response.headers["Cache-Control"] = "private, no-store"
    if request.url.path.endswith("/export"):
        response.headers["Content-Disposition"] = f'attachment; filename="profile-{pid}.json"'
    return dict(
        format="visioniq-contrast-profile-v1",
        profile=await describe(db, p),
        versions=versions,
        inspections=[inspection(job) for job in inspections],
    )


class Label(Input):
    job_id: UUID
    anomalous: StrictBool


class Evaluation(Input):
    version: int = Field(ge=1)
    labels: list[Label] = Field(min_length=2, max_length=500)


@router.post("/{pid}/evaluate")
async def evaluate(pid: UUID, data: Evaluation, scope: Scope, db: DB, response: Response) -> Json:
    """Compare explicit ground truth with completed held-out inspections of one revision."""
    await get(db, scope, pid)
    labels = {item.job_id: item.anomalous for item in data.labels}
    if len(labels) != len(data.labels) or len(set(labels.values())) != 2:
        raise HTTPException(422, "Supply unique inspection labels with both classes")
    jobs = list(
        await db.scalars(
            select(Job)
            .options(undefer(Job.result))
            .where(
                scope.where(Job.workspace_id),
                Job.profile_id == pid,
                Job.task == "anomaly",
                Job.status == "succeeded",
                Job.id.in_(labels),
                Job.params["profile_version"].as_integer() == data.version,
            )
        )
    )
    refs = await db.scalar(
        select(Job.params)
        .join(Version, Version.fit_id == Job.id)
        .where(
            scope.where(Job.workspace_id),
            Job.profile_id == pid,
            Version.profile_id == pid,
            Version.number == data.version,
        )
    )
    inputs = {str(j.media_asset_id) for j in jobs}
    if not refs or len(inputs) != len(labels) or inputs.intersection(refs["media_ids"]):
        raise HTTPException(422, "Choose distinct held-out inspections of the selected version")
    tp = tn = fp = fn = 0
    for job in jobs:
        if job.result is None or not isinstance(job.result.get("anomalous"), bool):
            raise HTTPException(422, "Missing decision")
        if job.result["anomalous"]:
            if labels[job.id]:
                tp += 1
            else:
                fp += 1
        elif labels[job.id]:
            fn += 1
        else:
            tn += 1
    response.headers["Cache-Control"] = "private, no-store"
    return dict(
        profile_id=pid,
        version=data.version,
        n=len(labels),
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn),
        specificity=tn / (tn + fp),
        f1=2 * tp / (2 * tp + fp + fn),
        accuracy=(tp + tn) / len(labels),
    )
