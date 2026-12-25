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
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis.asyncio import Redis

KEY_PREFIX: Final = "visioniq:model-workers:"
REPORT_VERSION: Final = 1
_MAX_REPORTS: Final = 64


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


async def read_reports(redis: Redis, *, now: float | None = None) -> list[WorkerReport]:
    """Every live worker's latest report (malformed reports are ignored)."""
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
        (r for r in reports if current - 30 <= r.reported_at <= current + 5),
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
