"""Run-level observations independent of per-iteration benchmark samples."""

import uuid
from datetime import datetime

from sqlalchemy import BigInteger, ForeignKey, Identity, String, func
from sqlalchemy.orm import Mapped, mapped_column

from visioniq.db.base import Base


class PerformanceMeasurement(Base):
    __tablename__ = "run_measurements"
    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    job_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("analysis_jobs.id", ondelete="CASCADE"), unique=True
    )
    source: Mapped[str] = mapped_column(String(8))
    task: Mapped[str] = mapped_column(String(32))
    model_key: Mapped[str] = mapped_column(String(100))
    device: Mapped[str] = mapped_column(String(16))
    frames: Mapped[int]
    wall_ms: Mapped[float]
    preprocess_ms: Mapped[float]
    inference_ms: Mapped[float]
    postprocess_ms: Mapped[float]
    p95_ms: Mapped[float | None]
    load_ms: Mapped[float | None]
    cpu_ms: Mapped[float | None]
    peak_rss_mb: Mapped[float | None]
    accelerator_mb: Mapped[float | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
