"""``/api/v1/models`` and ``/api/v1/system/workers`` (Model Lab; docs/api-reference.md#models).

The catalogue is the code registry (plus the development fake when its setting enables it),
joined with **live worker reports** from Redis: a model is shown as available only while a
running worker reports its weights verified and its last load not failed. Nothing here is a
claim the system has not checked.

Usage figures are this workspace's own measurements (``run_measurements``).
"""

import hashlib
import time
from typing import Annotated, Any

from fastapi import APIRouter, Query, Response
from pydantic import BaseModel, Field
from redis.exceptions import RedisError
from sqlalchemy import func, select

from visioniq.api.deps import DbSessionDep, ResourcesDep, SettingsDep
from visioniq.core.errors import NotFoundError
from visioniq.core.logging import get_logger
from visioniq.core.security.cookies import no_store
from visioniq.ml.catalogue import DET
from visioniq.modules.analysis.detectors import FAKE_MODEL_KEY, enabled_models
from visioniq.modules.analysis.models import AnalysisJob
from visioniq.modules.analysis.states import UNFINISHED, JobStatus
from visioniq.modules.identity.dependencies import CurrentWorkspaceDep
from visioniq.modules.model_catalog.specs import REGISTRY, ModelSpec
from visioniq.modules.model_catalog.status import WorkerReport, availability, read_reports
from visioniq.modules.performance.models import PerformanceMeasurement

logger = get_logger(__name__)

router = APIRouter(tags=["models"])

MAX_CLASS_NAMES = 1000


class AvailabilityItem(BaseModel):
    available: bool
    reason: str = Field(
        description="available | no_worker | weights_missing | checksum_mismatch | load_failed"
    )
    loaded_on: int = Field(description="Live workers that have the model in memory.")
    workers: int = Field(description="Live workers that can serve the model.")
    device: str | None
    load_ms: float | None
    error: str | None


class CardItem(BaseModel):
    architecture: str
    version: str
    code_license: str
    weights_license: str
    datasets: str
    reference_metrics: str
    hardware: str
    limitations: list[str]


class UsageItem(BaseModel):
    """This workspace's measured runs of the model (job measurements)."""

    runs: int
    frames: int
    mean_latency_ms: float | None = Field(description="Mean per-frame model time (pre+inf+post).")
    p95_latency_ms: float | None
    mean_load_ms: float | None
    last_run_at: str | None


class ModelItem(BaseModel):
    key: str
    task: str
    display_name: str
    framework: str
    framework_version: str
    variant: str
    license: str
    approved_use: str
    development_only: bool = Field(description="True for the fake detector (tests and demos).")
    input_size: int
    class_count: int
    segmentation_kind: str | None
    weights_sha256: str | None
    weights_size_bytes: int | None
    card: CardItem
    jobs: AvailabilityItem = Field(description="Availability for analyses (job workers).")
    live: AvailabilityItem = Field(description="Availability for live detection.")


class ModelDetail(ModelItem):
    class_names: list[str]
    usage: UsageItem


class ModelList(BaseModel):
    items: list[ModelItem]
    workers_seen: int
    status_available: bool = Field(description="False when worker reports could not be read.")


class WorkerModelItem(BaseModel):
    key: str
    weights: str
    loaded: bool
    load_ms: float | None
    error: str | None


class WorkerItem(BaseModel):
    worker_id: str
    role: str
    device: str
    accelerator: str | None
    framework: dict[str, str]
    started_at: float
    reported_at: float
    seconds_since_report: float
    uptime_s: float
    peak_rss_mb: float | None
    models: list[WorkerModelItem]


class QueueItem(BaseModel):
    queued: int
    running: int
    cancelling: int


class WorkerHealth(BaseModel):
    status_available: bool
    workers: list[WorkerItem]
    queue: QueueItem = Field(description="This workspace's unfinished analyses.")


def _label(worker_id: str) -> str:
    """A stable, opaque worker label (the raw identifier names the host)."""
    return "worker-" + hashlib.sha256(worker_id.encode()).hexdigest()[:10]


def _catalogue(settings: Any) -> dict[str, ModelSpec]:
    return {
        **REGISTRY,
        **(
            {FAKE_MODEL_KEY: ModelSpec(FAKE_MODEL_KEY, "detection")}
            if enabled_models(settings)
            else {}
        ),
    }


def _availability(spec: ModelSpec, reports: list[WorkerReport], role: str) -> AvailabilityItem:
    if spec.key == FAKE_MODEL_KEY and role == "jobs":
        # The fake detector runs in any job worker with no weights; live detection needs a live
        # worker that reports it (its own settings enable the fake too).
        return AvailabilityItem(
            available=True,
            reason="available",
            loaded_on=0,
            workers=0,
            device=None,
            load_ms=None,
            error=None,
        )
    found = availability(spec.key, reports, role=role)
    return AvailabilityItem(
        available=found.available,
        reason=found.reason,
        loaded_on=found.loaded_on,
        workers=found.workers,
        device=found.device,
        load_ms=found.load_ms,
        error=found.error,
    )


def _item(spec: ModelSpec, reports: list[WorkerReport]) -> dict[str, Any]:
    return {
        "key": spec.key,
        "task": spec.task,
        "display_name": spec.display_name,
        "framework": spec.framework,
        "framework_version": spec.framework_version,
        "variant": spec.variant,
        "license": spec.license,
        "approved_use": spec.approved_use,
        "development_only": spec.key == FAKE_MODEL_KEY,
        "input_size": spec.input_size,
        "class_count": len(spec.class_names),
        "segmentation_kind": spec.segmentation_kind,
        "weights_sha256": spec.digest,
        "weights_size_bytes": spec.size,
        "card": CardItem(
            architecture=spec.display_name,
            version=spec.variant,
            code_license=spec.license,
            weights_license="Check training data and weight terms before use"
            if spec.digest
            else "No pretrained weights",
            datasets="COCO" if spec.key == DET else "ImageNet" if spec.digest else "None",
            reference_metrics="See workspace measurements",
            hardware="CPU",
            limitations=[spec.limitation],
        ),
        "jobs": _availability(spec, reports, "jobs"),
        "live": _availability(spec, reports, "live"),
    }


async def _reports(resources: Any) -> tuple[list[WorkerReport], bool]:
    try:
        return await read_reports(resources.redis), True
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("model_status_unavailable", error_type=type(exc).__name__)
        return [], False


@router.get("/catalog", summary="Model catalogue with live availability")
async def list_models(
    response: Response,
    _scope: CurrentWorkspaceDep,
    settings: SettingsDep,
    resources: ResourcesDep,
    task: Annotated[str | None, Query(max_length=16)] = None,
) -> ModelList:
    no_store(response)
    reports, ok = await _reports(resources)
    specs = [s for s in _catalogue(settings).values() if task is None or s.task == task]
    return ModelList(
        items=[ModelItem(**_item(spec, reports)) for spec in specs],
        workers_seen=len(reports),
        status_available=ok,
    )


@router.get("/models/{model_key}", summary="One model: card, classes, availability, usage")
async def read_model(
    model_key: str,
    response: Response,
    scope: CurrentWorkspaceDep,
    settings: SettingsDep,
    resources: ResourcesDep,
    session: DbSessionDep,
) -> ModelDetail:
    no_store(response)
    spec = _catalogue(settings).get(model_key)
    if spec is None:
        raise NotFoundError
    reports, _ = await _reports(resources)
    per_frame = (
        PerformanceMeasurement.preprocess_ms
        + PerformanceMeasurement.inference_ms
        + PerformanceMeasurement.postprocess_ms
    )
    row: Any = (
        await session.execute(
            select(
                func.count(),
                func.coalesce(func.sum(PerformanceMeasurement.frames), 0),
                func.avg(per_frame),
                func.percentile_cont(0.95).within_group(per_frame),
                func.avg(PerformanceMeasurement.load_ms),
                func.max(PerformanceMeasurement.created_at),
            ).where(
                scope.where(PerformanceMeasurement.workspace_id),
                PerformanceMeasurement.model_key == model_key,
            )
        )
    ).one()
    runs, frames, mean_ms, p95_ms, load_ms, last = row
    return ModelDetail(
        **_item(spec, reports),
        class_names=list(spec.class_names[:MAX_CLASS_NAMES]),
        usage=UsageItem(
            runs=int(runs),
            frames=int(frames),
            mean_latency_ms=float(mean_ms) if mean_ms is not None else None,
            p95_latency_ms=float(p95_ms) if p95_ms is not None else None,
            mean_load_ms=float(load_ms) if load_ms is not None else None,
            last_run_at=last.isoformat() if last is not None else None,
        ),
    )


@router.get("/system/workers", summary="Model workers and this workspace's queue")
async def worker_health(
    response: Response,
    scope: CurrentWorkspaceDep,
    resources: ResourcesDep,
    session: DbSessionDep,
) -> WorkerHealth:
    """Workers are listed while their last report is fresh (they expire after three missed
    reports). Framework versions and memory are what each worker measured itself."""
    no_store(response)
    reports, ok = await _reports(resources)
    now = time.time()
    counts = dict(
        (
            await session.execute(
                select(AnalysisJob.status, func.count())
                .where(
                    scope.where(AnalysisJob.workspace_id),
                    AnalysisJob.status.in_([s.value for s in UNFINISHED]),
                )
                .group_by(AnalysisJob.status)
            )
        ).all()
    )
    return WorkerHealth(
        status_available=ok,
        workers=[
            WorkerItem(
                worker_id=_label(r.worker_id),
                role=r.role,
                device=r.device,
                accelerator=r.accelerator,
                framework=r.framework,
                started_at=r.started_at,
                reported_at=r.reported_at,
                seconds_since_report=max(0.0, now - r.reported_at),
                uptime_s=max(0.0, now - r.started_at),
                peak_rss_mb=r.peak_rss_mb,
                models=[
                    WorkerModelItem(
                        key=key,
                        weights=m.weights,
                        loaded=m.loaded,
                        load_ms=m.load_ms,
                        error=m.error,
                    )
                    for key, m in sorted(r.models.items())
                ],
            )
            for r in reports
        ],
        queue=QueueItem(
            queued=int(counts.get(JobStatus.QUEUED.value, 0)),
            running=int(counts.get(JobStatus.RUNNING.value, 0)),
            cancelling=int(counts.get(JobStatus.CANCELLING.value, 0)),
        ),
    )
