"""``/api/v1/performance`` (Performance Lab; docs/api-reference.md#performance).

Every figure is computed in PostgreSQL from ``run_measurements``, the rows the workers
wrote as they ran (one per analysis job, one per recorded live request). Nothing is
estimated or simulated: with no measurements the answer says so (``runs`` 0, nulls).

**Latency** is per frame: preprocessing + inference + postprocessing, the model's own time.
``median``/``p95`` are over runs (each run's per-frame mean), so a long video counts once.
**Throughput** is frames per second of wall time (all frames / all wall time). **CPU** is the
worker process's CPU milliseconds per frame. Memory figures are the workers' own readings.
"""

import csv
import io
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import ColumnElement, func, literal_column, select

from visioniq.api.deps import DbSessionDep, ResourcesDep
from visioniq.core.security.cookies import no_store
from visioniq.modules.identity.dependencies import CurrentWorkspaceDep
from visioniq.modules.identity.workspaces import WorkspaceScope
from visioniq.modules.performance.models import PerformanceMeasurement as Measurement

router = APIRouter(prefix="/performance", tags=["performance"])

Window = Literal["1h", "24h", "7d", "30d", "90d", "all"]
_WINDOWS: dict[str, timedelta | None] = {
    "1h": timedelta(hours=1),
    "24h": timedelta(days=1),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
    "90d": timedelta(days=90),
    "all": None,
}
_BUCKETS = {"1h": "minute", "24h": "hour", "7d": "hour", "30d": "day", "90d": "day", "all": "day"}
EXPORT_LIMIT = 100_000

_PER_FRAME = Measurement.preprocess_ms + Measurement.inference_ms + Measurement.postprocess_ms


class Stats(BaseModel):
    runs: int
    frames: int
    mean_latency_ms: float | None
    median_latency_ms: float | None
    p95_latency_ms: float | None
    mean_inference_ms: float | None
    mean_preprocess_ms: float | None
    mean_postprocess_ms: float | None
    throughput_fps: float | None = Field(description="Frames per second of wall time.")
    mean_cpu_ms_per_frame: float | None
    mean_load_ms: float | None = Field(description="Mean model load time when a run loaded it.")
    loads: int
    peak_rss_mb: float | None
    peak_accelerator_mb: float | None


class GroupStats(Stats):
    model_key: str
    task: str
    device: str
    source: str


class Summary(BaseModel):
    window: str
    overall: Stats
    groups: list[GroupStats]


class Point(BaseModel):
    bucket: datetime
    runs: int
    frames: int
    mean_latency_ms: float | None
    p95_latency_ms: float | None
    throughput_fps: float | None


class Series(BaseModel):
    window: str
    bucket: str
    model_key: str | None
    points: list[Point]


class MeasurementItem(BaseModel):
    id: int
    job_id: uuid.UUID | None
    source: str
    task: str
    model_key: str
    device: str
    frames: int
    wall_ms: float
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    p95_ms: float | None
    load_ms: float | None
    cpu_ms: float | None
    peak_rss_mb: float | None
    accelerator_mb: float | None
    created_at: datetime


class MeasurementPage(BaseModel):
    items: list[MeasurementItem]
    next_cursor: int | None


def _filters(
    scope: WorkspaceScope,
    window: str,
    model_key: str | None,
    task: str | None,
    device: str | None,
    source: str | None,
) -> list[ColumnElement[bool]]:
    conditions: list[ColumnElement[bool]] = [scope.where(Measurement.workspace_id)]
    span = _WINDOWS[window]
    if span is not None:
        conditions.append(Measurement.created_at >= func.now() - span)
    if model_key:
        conditions.append(Measurement.model_key == model_key)
    if task:
        conditions.append(Measurement.task == task)
    if device:
        conditions.append(Measurement.device == device)
    if source:
        conditions.append(Measurement.source == source)
    return conditions


def _aggregates() -> list[Any]:
    return [
        func.count().label("runs"),
        func.coalesce(func.sum(Measurement.frames), 0).label("frames"),
        func.avg(_PER_FRAME).label("mean_latency_ms"),
        func.percentile_cont(0.5).within_group(_PER_FRAME).label("median_latency_ms"),
        func.percentile_cont(0.95).within_group(_PER_FRAME).label("p95_latency_ms"),
        func.avg(Measurement.inference_ms).label("mean_inference_ms"),
        func.avg(Measurement.preprocess_ms).label("mean_preprocess_ms"),
        func.avg(Measurement.postprocess_ms).label("mean_postprocess_ms"),
        (
            func.sum(Measurement.frames) * 1000.0 / func.nullif(func.sum(Measurement.wall_ms), 0)
        ).label("throughput_fps"),
        (func.sum(Measurement.cpu_ms) / func.nullif(func.sum(Measurement.frames), 0)).label(
            "mean_cpu_ms_per_frame"
        ),
        func.avg(Measurement.load_ms).label("mean_load_ms"),
        func.count(Measurement.load_ms).label("loads"),
        func.max(Measurement.peak_rss_mb).label("peak_rss_mb"),
        func.max(Measurement.accelerator_mb).label("peak_accelerator_mb"),
    ]


def _stats(row: Any) -> dict[str, Any]:
    values = row._mapping
    out: dict[str, Any] = {}
    for key in Stats.model_fields:
        value = values[key]
        if key in ("runs", "frames", "loads"):
            out[key] = int(value or 0)
        else:
            out[key] = float(value) if value is not None else None
    return out


Filters = dict[str, Any]


@router.get("/summary", summary="Latency, throughput and resources, overall and per model")
async def summary(
    response: Response,
    scope: CurrentWorkspaceDep,
    session: DbSessionDep,
    window: Window = "7d",
    model_key: Annotated[str | None, Query(max_length=64)] = None,
    task: Annotated[str | None, Query(max_length=16)] = None,
    device: Literal["cpu", "mps"] | None = None,
    source: Literal["job", "live"] | None = None,
) -> Summary:
    no_store(response)
    conditions = _filters(scope, window, model_key, task, device, source)
    overall = (await session.execute(select(*_aggregates()).where(*conditions))).one()
    groups = (
        await session.execute(
            select(
                Measurement.model_key,
                Measurement.task,
                Measurement.device,
                Measurement.source,
                *_aggregates(),
            )
            .where(*conditions)
            .group_by(
                Measurement.model_key, Measurement.task, Measurement.device, Measurement.source
            )
            .order_by(func.count().desc())
        )
    ).all()
    return Summary(
        window=window,
        overall=Stats(**_stats(overall)),
        groups=[
            GroupStats(
                model_key=g.model_key, task=g.task, device=g.device, source=g.source, **_stats(g)
            )
            for g in groups
        ],
    )


@router.get("/timeseries", summary="Latency and throughput over time")
async def timeseries(
    response: Response,
    scope: CurrentWorkspaceDep,
    session: DbSessionDep,
    window: Window = "7d",
    model_key: Annotated[str | None, Query(max_length=64)] = None,
    task: Annotated[str | None, Query(max_length=16)] = None,
    device: Literal["cpu", "mps"] | None = None,
    source: Literal["job", "live"] | None = None,
) -> Series:
    no_store(response)
    unit = _BUCKETS[window]
    bucket = func.date_trunc(literal_column(f"'{unit}'"), Measurement.created_at).label("bucket")
    rows = (
        await session.execute(
            select(
                bucket,
                func.count().label("runs"),
                func.coalesce(func.sum(Measurement.frames), 0).label("frames"),
                func.avg(_PER_FRAME).label("mean_latency_ms"),
                func.percentile_cont(0.95).within_group(_PER_FRAME).label("p95_latency_ms"),
                (
                    func.sum(Measurement.frames)
                    * 1000.0
                    / func.nullif(func.sum(Measurement.wall_ms), 0)
                ).label("throughput_fps"),
            )
            .where(*_filters(scope, window, model_key, task, device, source))
            .group_by(bucket)
            .order_by(bucket)
            .limit(2000)
        )
    ).all()
    return Series(
        window=window,
        bucket=unit,
        model_key=model_key,
        points=[
            Point(
                bucket=r.bucket,
                runs=int(r.runs),
                frames=int(r.frames),
                mean_latency_ms=float(r.mean_latency_ms) if r.mean_latency_ms is not None else None,
                p95_latency_ms=float(r.p95_latency_ms) if r.p95_latency_ms is not None else None,
                throughput_fps=float(r.throughput_fps) if r.throughput_fps is not None else None,
            )
            for r in rows
        ],
    )


def _item(m: Measurement) -> MeasurementItem:
    return MeasurementItem(
        id=m.id,
        job_id=m.job_id,
        source=m.source,
        task=m.task,
        model_key=m.model_key,
        device=m.device,
        frames=m.frames,
        wall_ms=m.wall_ms,
        preprocess_ms=m.preprocess_ms,
        inference_ms=m.inference_ms,
        postprocess_ms=m.postprocess_ms,
        p95_ms=m.p95_ms,
        load_ms=m.load_ms,
        cpu_ms=m.cpu_ms,
        peak_rss_mb=m.peak_rss_mb,
        accelerator_mb=m.accelerator_mb,
        created_at=m.created_at,
    )


@router.get("/measurements", summary="Individual measurements, newest first")
async def measurements(
    response: Response,
    scope: CurrentWorkspaceDep,
    session: DbSessionDep,
    window: Window = "7d",
    model_key: Annotated[str | None, Query(max_length=64)] = None,
    task: Annotated[str | None, Query(max_length=16)] = None,
    device: Literal["cpu", "mps"] | None = None,
    source: Literal["job", "live"] | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    cursor: Annotated[int | None, Query(ge=1)] = None,
) -> MeasurementPage:
    no_store(response)
    query = select(Measurement).where(*_filters(scope, window, model_key, task, device, source))
    if cursor is not None:
        query = query.where(Measurement.id < cursor)
    rows = list(await session.scalars(query.order_by(Measurement.id.desc()).limit(limit + 1)))
    items = rows[:limit]
    return MeasurementPage(
        items=[_item(m) for m in items],
        next_cursor=items[-1].id if len(rows) > limit else None,
    )


_EXPORT_COLUMNS = list(MeasurementItem.model_fields)


@router.get("/export", summary="Measurements as CSV")
async def export(
    scope: CurrentWorkspaceDep,
    resources: ResourcesDep,
    window: Window = "30d",
    model_key: Annotated[str | None, Query(max_length=64)] = None,
    task: Annotated[str | None, Query(max_length=16)] = None,
    device: Literal["cpu", "mps"] | None = None,
    source: Literal["job", "live"] | None = None,
) -> StreamingResponse:
    """Up to 100,000 rows, newest first, streamed with their own database session."""
    conditions = _filters(scope, window, model_key, task, device, source)

    async def body() -> AsyncIterator[bytes]:
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(_EXPORT_COLUMNS)
        async with resources.session_factory() as session:
            result = await session.stream_scalars(
                select(Measurement)
                .where(*conditions)
                .order_by(Measurement.id.desc())
                .limit(EXPORT_LIMIT)
                .execution_options(yield_per=1000)
            )
            count = 0
            async for m in result:
                row = _item(m).model_dump(mode="json")
                writer.writerow([row[c] for c in _EXPORT_COLUMNS])
                count += 1
                if count % 500 == 0:
                    yield buffer.getvalue().encode()
                    buffer.seek(0)
                    buffer.truncate()
        yield buffer.getvalue().encode()

    return StreamingResponse(
        body(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": f'attachment; filename="visioniq-performance-{window}.csv"',
        },
    )
