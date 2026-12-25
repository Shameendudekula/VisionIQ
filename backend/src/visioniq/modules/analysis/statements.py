"""Every status change, as one compare-and-set statement (ADR-0013, decision 4).

Each ``UPDATE`` names the statuses it expects in its ``WHERE`` clause, so the API, the worker, its
watchdog and the reaper can race freely: whoever writes first wins, and a write that matches no row
changes nothing. ``RETURNING`` tells the caller whether it won. Times are the database's ``now()``.

The statements are SQLAlchemy Core, so the async API session and the synchronous worker,
watchdog and reaper sessions execute exactly the same SQL.
"""

import uuid
from collections.abc import Iterable
from datetime import timedelta

from sqlalchemy import Update, case, func, literal, update

from visioniq.modules.analysis.models import AnalysisJob
from visioniq.modules.analysis.states import (
    FINISHED,
    QUEUED_FAILURES,
    RUNNING_FAILURES,
    JobError,
    JobStatus,
    allowed,
)

_NOW = func.now()


def transition(
    job_id: uuid.UUID,
    expected: Iterable[JobStatus],
    target: JobStatus,
    *,
    error: JobError | None = None,
    claim_token: uuid.UUID | None = None,
) -> Update:
    """``expected`` -> ``target``; ``error`` is required exactly when ``target`` is ``failed``.
    The worker passes its ``claim_token``, so it can only change a job it claimed."""
    sources = tuple(expected)
    if not sources or not all(allowed(source, target) for source in sources):
        raise ValueError("not an allowed transition")
    if (target is JobStatus.FAILED) != (error is not None):
        raise ValueError("an error code goes with failed, and only with failed")
    if error is not None:
        reasons = QUEUED_FAILURES if JobStatus.QUEUED in sources else RUNNING_FAILURES
        if error not in reasons or len(sources) != 1:
            raise ValueError("this failure reason does not apply to that status")
    values: dict[str, object] = {"status": target.value, "error_code": error}
    if target in FINISHED:
        values["finished_at"] = _NOW
    statement = update(AnalysisJob).where(
        AnalysisJob.id == job_id, AnalysisJob.status.in_([s.value for s in sources])
    )
    if claim_token is not None:
        statement = statement.where(AnalysisJob.claim_token == claim_token)
    return (
        statement.values(**values)
        .returning(AnalysisJob.id)
        .execution_options(synchronize_session=False)
    )


def succeed(
    job_id: uuid.UUID,
    *,
    claim_token: uuid.UUID,
    timings: dict[str, float],
    summary: dict[str, object],
) -> Update:
    """The final write (decision 5.6): ``running`` -> ``succeeded``, by the worker that claimed
    the job. It runs first in the transaction that inserts the detections and holds the job's row
    lock until that commits, so a concurrent or repeated final write waits, then matches nothing."""
    return (
        update(AnalysisJob)
        .where(
            AnalysisJob.id == job_id,
            AnalysisJob.status == JobStatus.RUNNING.value,
            AnalysisJob.claim_token == claim_token,
        )
        .values(
            status=JobStatus.SUCCEEDED.value, timings=timings, summary=summary, finished_at=_NOW
        )
        .returning(AnalysisJob.id)
        .execution_options(synchronize_session=False)
    )


def claim(job_id: uuid.UUID, *, deadline_s: int, device: str, claim_token: uuid.UUID) -> Update:
    """``queued`` -> ``running`` (decision 5.1). Fixes the job's deadline from the database clock;
    returns what the worker needs, plus the database time, so the worker can compute how much of
    the deadline is left without trusting its own clock."""
    return (
        update(AnalysisJob)
        .where(AnalysisJob.id == job_id, AnalysisJob.status == JobStatus.QUEUED.value)
        .values(
            status=JobStatus.RUNNING.value,
            started_at=_NOW,
            heartbeat_at=_NOW,
            deadline_at=_NOW + timedelta(seconds=deadline_s),
            device=device,
            claim_token=claim_token,
        )
        .returning(
            AnalysisJob.id,
            AnalysisJob.workspace_id,
            AnalysisJob.media_asset_id,
            AnalysisJob.model_key,
            AnalysisJob.params,
            AnalysisJob.deadline_at,
            _NOW.label("database_now"),
        )
        .execution_options(synchronize_session=False)
    )


def heartbeat(job_id: uuid.UUID, claim_token: uuid.UUID) -> Update:
    """Refresh ``heartbeat_at`` while the job is running or cancelling and inside its deadline."""
    return (
        update(AnalysisJob)
        .where(
            AnalysisJob.id == job_id,
            AnalysisJob.claim_token == claim_token,
            AnalysisJob.status.in_([JobStatus.RUNNING.value, JobStatus.CANCELLING.value]),
            AnalysisJob.deadline_at > _NOW,
        )
        .values(heartbeat_at=_NOW)
        .returning(AnalysisJob.id)
        .execution_options(synchronize_session=False)
    )


def expire(job_id: uuid.UUID, claim_token: uuid.UUID) -> Update:
    """The deadline has passed (decision 6a): ``running`` -> ``failed`` (``timeout``), or
    ``cancelling`` -> ``cancelled``. Matches nothing before the deadline, judged by the database
    clock. Returns the new status."""
    running = AnalysisJob.status == JobStatus.RUNNING.value
    return (
        update(AnalysisJob)
        .where(
            AnalysisJob.id == job_id,
            AnalysisJob.claim_token == claim_token,
            AnalysisJob.status.in_([JobStatus.RUNNING.value, JobStatus.CANCELLING.value]),
            AnalysisJob.deadline_at <= _NOW,
        )
        .values(
            status=case(
                (running, literal(JobStatus.FAILED.value)), else_=JobStatus.CANCELLED.value
            ),
            error_code=case((running, literal(JobError.TIMEOUT.value)), else_=None),
            finished_at=_NOW,
        )
        .returning(AnalysisJob.id, AnalysisJob.status)
        .execution_options(synchronize_session=False)
    )


def reap_stale(stale_after_s: int) -> Update:
    """Running or cancelling jobs whose heartbeat stopped (decision 6b): ``running`` -> ``failed``
    (``worker_lost``), ``cancelling`` -> ``cancelled``."""
    running = AnalysisJob.status == JobStatus.RUNNING.value
    return (
        update(AnalysisJob)
        .where(
            AnalysisJob.status.in_([JobStatus.RUNNING.value, JobStatus.CANCELLING.value]),
            AnalysisJob.heartbeat_at < _NOW - timedelta(seconds=stale_after_s),
        )
        .values(
            status=case(
                (running, literal(JobStatus.FAILED.value)), else_=JobStatus.CANCELLED.value
            ),
            error_code=case((running, literal(JobError.WORKER_LOST.value)), else_=None),
            finished_at=_NOW,
        )
        .returning(AnalysisJob.id, AnalysisJob.status)
        .execution_options(synchronize_session=False)
    )


def reap_not_started(not_started_after_s: int) -> Update:
    """Queued jobs that no worker started in time: ``queued`` -> ``failed`` (``not_started``)."""
    return (
        update(AnalysisJob)
        .where(
            AnalysisJob.status == JobStatus.QUEUED.value,
            AnalysisJob.created_at < _NOW - timedelta(seconds=not_started_after_s),
        )
        .values(
            status=JobStatus.FAILED.value,
            error_code=JobError.NOT_STARTED.value,
            finished_at=_NOW,
        )
        .returning(AnalysisJob.id)
        .execution_options(synchronize_session=False)
    )
