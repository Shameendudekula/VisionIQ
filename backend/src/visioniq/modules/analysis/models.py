"""``analysis_jobs`` and ``detections`` (Phase 3, batch B9; ADR-0013; docs/database-design.md).

- PostgreSQL is the source of truth for a job's state; the Celery message carries only its ID.
- Status changes are compare-and-set writes (:mod:`.statements`); CHECK constraints make invalid
  combinations impossible even for code that bypasses them: a ``failed`` job has an error code and
  nothing else does, and exactly the finished statuses have ``finished_at``.
- All times come from the database clock (``now()``), never a worker's clock.
- ``claim_token`` is a random value the claiming worker writes with ``queued`` -> ``running``; the
  worker's later writes (heartbeat, finish, failure) require it, so only the worker that claimed a
  job can complete it, and an ambiguous claim is resolved by reading it back.
- ``deadline_at`` is fixed when a worker claims the job (``started_at`` + the deadline setting), so
  the watchdog and the reaper judge each job by the deadline it started with.
- Deleting a media item deletes its jobs, and a job's detections go with it (``CASCADE``). The
  workspace ``RESTRICT``s, like ``media_assets``.
- ``model_key`` names a model of the code registry; the ``ml_models`` table and its foreign key
  arrive with the real detector (B10, owner decision D).
- ``UNIQUE (job_id, ordinal)``: a job's detections are written once, in one transaction with the
  final ``running`` -> ``succeeded`` compare-and-set; a duplicate write fails instead of adding
  rows.
"""

import uuid
from collections.abc import Iterable
from datetime import datetime
from typing import Any

from sqlalchemy import (
    DDL,
    REAL,
    BigInteger,
    CheckConstraint,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    UniqueConstraint,
    event,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from visioniq.db import notify as notify_sql
from visioniq.db.base import Base
from visioniq.db.columns import CreatedAt, UUIDPrimaryKey
from visioniq.modules.analysis.states import FINISHED, JobError, JobStatus, Task

MODEL_KEY_MAX_LENGTH = 64
CLASS_NAME_MAX_LENGTH = 64


def _in(column: str, values: Iterable[str]) -> str:
    quoted = ", ".join(f"'{value}'" for value in sorted(values))
    return f"{column} IN ({quoted})"


_FINISHED_SQL = _in("status", FINISHED)
UNFINISHED_SQL = "status IN ('queued', 'running', 'cancelling')"


class AnomalyProfile(Base):
    __tablename__ = "anomaly_profiles"
    __table_args__ = (UniqueConstraint("workspace_id", "name"),)
    id: Mapped[UUIDPrimaryKey]
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(80))
    model_key: Mapped[str] = mapped_column(String(64))
    media_ids: Mapped[list[str]] = mapped_column(JSONB)
    latest_fit: Mapped[uuid.UUID]
    threshold: Mapped[float | None]


class AnalysisJob(Base):
    __tablename__ = "analysis_jobs"
    __table_args__ = (
        CheckConstraint(_in("task", list(Task)), name="task_allowed"),
        CheckConstraint(_in("status", list(JobStatus)), name="status_allowed"),
        CheckConstraint(
            f"error_code IS NULL OR {_in('error_code', list(JobError))}", name="error_code_allowed"
        ),
        CheckConstraint(
            "(status = 'failed') = (error_code IS NOT NULL)", name="error_code_iff_failed"
        ),
        CheckConstraint(
            f"({_FINISHED_SQL}) = (finished_at IS NOT NULL)",
            name="finished_at_iff_finished",
        ),
        CheckConstraint(
            "(status = 'queued' AND started_at IS NULL) "
            "OR (status = 'cancelled' AND started_at IS NULL) "
            "OR (status = 'failed' AND error_code IN ('not_started', 'queue_unavailable') "
            "AND started_at IS NULL) "
            "OR (started_at IS NOT NULL AND deadline_at IS NOT NULL AND heartbeat_at IS NOT NULL)",
            name="started_jobs_have_times",
        ),
        CheckConstraint("device IS NULL OR device IN ('cpu', 'mps')", name="device_allowed"),
        # History newest first, per workspace (keyset pagination on created_at, id).
        Index("ix_analysis_jobs_workspace_id_created_at_id", "workspace_id", "created_at", "id"),
        # Unfinished jobs: the per-workspace limit and the reaper.
        Index(
            "ix_analysis_jobs_unfinished",
            "workspace_id",
            "status",
            postgresql_where=text(UNFINISHED_SQL),
        ),
    )

    id: Mapped[UUIDPrimaryKey]
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="RESTRICT")
    )
    profile_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("anomaly_profiles.id", ondelete="CASCADE"), index=True
    )
    retry_of_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("analysis_jobs.id", ondelete="SET NULL")
    )
    media_asset_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("media_assets.id", ondelete="CASCADE"), index=True
    )
    task: Mapped[str] = mapped_column(String(16))
    model_key: Mapped[str] = mapped_column(String(MODEL_KEY_MAX_LENGTH))
    status: Mapped[str] = mapped_column(String(16))
    params: Mapped[dict[str, Any]] = mapped_column(JSONB)
    device: Mapped[str | None] = mapped_column(String(8))
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB, deferred=True)
    artifact: Mapped[bytes | None] = mapped_column(deferred=True)
    artifact_type: Mapped[str | None] = mapped_column(String(16))
    progress: Mapped[int] = mapped_column(server_default="0")
    dispatched_at: Mapped[datetime | None]
    claim_token: Mapped[uuid.UUID | None]
    error_code: Mapped[str | None] = mapped_column(String(32))
    timings: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[CreatedAt]
    started_at: Mapped[datetime | None]
    heartbeat_at: Mapped[datetime | None]
    deadline_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class CalibrationVersion(Base):
    """Append-only fit or threshold revision, kept with the owning profile."""

    __tablename__ = "calibration_versions"
    profile_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("anomaly_profiles.id", ondelete="CASCADE"), primary_key=True
    )
    number: Mapped[int] = mapped_column(primary_key=True)
    fit_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("analysis_jobs.id", ondelete="CASCADE"))
    override: Mapped[float | None]
    created_at: Mapped[CreatedAt]


class Detection(Base):
    """One box, in absolute pixels of the upright (EXIF-corrected) image, clipped to it."""

    __tablename__ = "detections"
    __table_args__ = (
        UniqueConstraint("job_id", "ordinal"),
        CheckConstraint("ordinal >= 0", name="ordinal_non_negative"),
        CheckConstraint("class_id >= 0", name="class_id_non_negative"),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="confidence_range"),
        CheckConstraint("x1 >= 0 AND y1 >= 0 AND x2 > x1 AND y2 > y1", name="box_valid"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("analysis_jobs.id", ondelete="CASCADE"))
    ordinal: Mapped[int] = mapped_column(Integer)
    class_id: Mapped[int] = mapped_column(Integer)
    class_name: Mapped[str] = mapped_column(String(CLASS_NAME_MAX_LENGTH))
    confidence: Mapped[float] = mapped_column(REAL)
    x1: Mapped[float] = mapped_column(REAL)
    y1: Mapped[float] = mapped_column(REAL)
    x2: Mapped[float] = mapped_column(REAL)
    y2: Mapped[float] = mapped_column(REAL)


class CatalogModel(Base):
    __tablename__ = "ml_models"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    task: Mapped[str] = mapped_column(String(16))
    sha256: Mapped[str | None] = mapped_column(String(64))


class PerformanceMeasurement(Base):
    __tablename__ = "performance_measurements"
    job_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("analysis_jobs.id", ondelete="CASCADE"), primary_key=True
    )
    model_key: Mapped[str] = mapped_column(
        ForeignKey("ml_models.key", ondelete="RESTRICT"), primary_key=True
    )
    iteration: Mapped[int] = mapped_column(primary_key=True)
    samples: Mapped[dict[str, Any]] = mapped_column(JSONB)


# The relay's NOTIFY trigger (migration f3a1c9d2b7e4), also for schemas built from these models.
event.listen(AnalysisJob.__table__, "after_create", DDL(notify_sql.JOB_FUNCTION_SQL))  # type: ignore[no-untyped-call]
event.listen(AnalysisJob.__table__, "after_create", DDL(notify_sql.JOB_TRIGGER_SQL))  # type: ignore[no-untyped-call]
