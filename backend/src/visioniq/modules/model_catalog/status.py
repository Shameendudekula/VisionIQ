"""Which models the running workers can actually serve (Model Lab; job submission).

Each model worker publishes a **status report** to Redis every ``8``
seconds, under ``visioniq:model-workers:{worker_id}`` with a time-to-live of 30 seconds, so a
stopped worker disappears on its own. A report says, per registry model, whether its weights file
is present and matches the pinned SHA-256. Load state, timings and errors are optional.
The Celery parent verifies files and package versions without loading child models.

The API never decides availability by itself: a real model is **available** only while at least
one live worker reports its weights verified and its last load attempt did not fail. The
development fake detector needs no worker report (it is enabled by a setting outside production).
"""

import json
import os
import socket
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, TypedDict

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis.asyncio import Redis

if TYPE_CHECKING:
    from visioniq.core.config import Settings

KEY_PREFIX: Final = "visioniq:model-workers:"
# On-demand mode only: the last capabilities a runtime of each role published, kept without
# expiry so that availability survives the runtime being scaled to zero.
SNAPSHOT_PREFIX: Final = "visioniq:model-capabilities:"
REPORT_VERSION: Final = 1
DEFAULT_MAX_AGE_S: Final = 30
_MAX_REPORTS: Final = 64


def report_ttl_s(interval_s: float) -> int:
    """A report lives for three intervals (at least the historical 30 s)."""
    return max(DEFAULT_MAX_AGE_S, int(3 * interval_s + 0.999))


class ReportOptions(TypedDict):
    max_age_s: float
    on_demand: bool


def report_options(settings: "Settings") -> ReportOptions:
    return {
        "max_age_s": report_ttl_s(settings.worker_report_interval_s),
        "on_demand": settings.ml_on_demand,
    }


class ModelReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    weights: str  # verified | missing | checksum_mismatch | not_required
    loaded: bool = False
    load_ms: float | None = None
    error: str | None = None


class WorkerReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    version: int
    worker_id: str
    role: str  # jobs | live
    device: str
    accelerator: str | None = None
    framework: dict[str, str] = Field(default_factory=dict)
    started_at: float
    reported_at: float
    peak_rss_mb: float | None = None
    models: dict[str, ModelReport] = Field(default_factory=dict)
    sessions: int = 0  # live workers: camera sessions open now


def worker_id(role: str) -> str:
    return f"{socket.gethostname()[:48]}:{os.getpid()}:{role}"


def report_key(worker: str) -> str:
    return KEY_PREFIX + worker


def encode_report(report: WorkerReport) -> str:
    return report.model_dump_json()


def snapshot_of(report: "WorkerReport") -> str:
    """What a snapshot keeps: capabilities only (no load state, timings, sessions or identity),
    so it changes, and is rewritten, only when weights or runtime compatibility change."""
    models = {
        key: ModelReport(weights=m.weights, error=m.error if not m.loaded else None)
        for key, m in sorted(report.models.items())
    }
    stable = report.model_copy(
        update={
            "worker_id": "on-demand:" + report.role,
            "started_at": 0.0,
            "reported_at": 0.0,
            "peak_rss_mb": None,
            "sessions": 0,
            "models": models,
        }
    )
    return stable.model_dump_json()


async def read_reports(
    redis: Redis,
    *,
    now: float | None = None,
    max_age_s: float = DEFAULT_MAX_AGE_S,
    on_demand: bool = False,
) -> list[WorkerReport]:
    """Every live worker's latest report (malformed reports are ignored). With ``on_demand``, a
    role that has no live worker is represented by its last capability snapshot, if any."""
    reports = await _live_reports(redis, now=now, max_age_s=max_age_s)
    if on_demand:
        reports += await _snapshots(redis, {r.role for r in reports}, now=now)
    return reports


async def _snapshots(redis: Redis, present: set[str], *, now: float | None) -> list[WorkerReport]:
    roles = [role for role in ("jobs", "live", "frame") if role not in present]
    if not roles:
        return []
    values = await redis.mget([SNAPSHOT_PREFIX + role for role in roles])
    current = now if now is not None else time.time()
    found = []
    for value in values:
        if value is None:
            continue
        try:
            report = WorkerReport.model_validate(json.loads(value))
        except (ValidationError, ValueError, TypeError):
            continue
        if report.version == REPORT_VERSION:
            found.append(report.model_copy(update={"reported_at": current}))
    return found


async def _live_reports(redis: Redis, *, now: float | None, max_age_s: float) -> list[WorkerReport]:
    keys: list[Any] = []
    async for key in redis.scan_iter(match=KEY_PREFIX + "*", count=100):
        keys.append(key)
        if len(keys) >= _MAX_REPORTS:
            break
    if not keys:
        return []
    values = await redis.mget(keys)
    reports = []
    for value in values:
        if value is None:
            continue
        try:
            report = WorkerReport.model_validate(json.loads(value))
        except (ValidationError, ValueError, TypeError):
            continue
        if report.version == REPORT_VERSION:
            reports.append(report)
    current = now if now is not None else time.time()
    return sorted(
        (r for r in reports if current - max_age_s <= r.reported_at <= current + 5),
        key=lambda r: r.worker_id,
    )


@dataclass(frozen=True, slots=True)
class Availability:
    available: bool
    reason: str  # available | no_worker | weights_missing | checksum_mismatch | load_failed
    loaded_on: int  # live workers that have it loaded
    workers: int  # live job workers that know it
    device: str | None
    load_ms: float | None
    error: str | None


def availability(
    model_key: str, reports: list[WorkerReport], *, role: str = "jobs"
) -> Availability:
    relevant = [
        (r, r.models[model_key]) for r in reports if r.role == role and model_key in r.models
    ]
    if not relevant:
        return Availability(False, "no_worker", 0, 0, None, None, None)
    verified = [(r, m) for r, m in relevant if m.weights in ("verified", "not_required")]
    loaded = sum(1 for _, m in relevant if m.loaded)
    if not verified:
        state = relevant[0][1].weights
        reason = "weights_missing" if state == "missing" else state  # or checksum_mismatch
        return Availability(False, reason, loaded, len(relevant), None, None, None)
    usable = [(r, m) for r, m in verified if m.error is None or m.loaded]
    if not usable:
        r, m = verified[0]
        return Availability(False, "load_failed", loaded, len(relevant), r.device, None, m.error)
    report, model = max(usable, key=lambda pair: pair[1].loaded)
    return Availability(
        True, "available", loaded, len(relevant), report.device, model.load_ms, None
    )


def available_keys(reports: list[WorkerReport], keys: Mapping[str, Any]) -> set[str]:
    return {key for key in keys if availability(key, reports).available}
