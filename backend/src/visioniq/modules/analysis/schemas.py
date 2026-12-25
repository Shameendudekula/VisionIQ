"""Request and response bodies for ``/api/v1/analyses`` (docs/api-design.md). Requests forbid
unknown fields, so a client cannot smuggle a workspace, status or result into a job."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from visioniq.modules.analysis.models import MODEL_KEY_MAX_LENGTH, AnalysisJob, Detection


class AnalysisParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="Minimum score kept.")


class CreateAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    media_id: uuid.UUID
    task: Literal["detection"]
    model_key: str = Field(min_length=1, max_length=MODEL_KEY_MAX_LENGTH)
    params: AnalysisParams = Field(default_factory=AnalysisParams)


class AnalysisItem(BaseModel):
    media_name: str | None = None
    profile_id: uuid.UUID | None = None
    retry_of_id: uuid.UUID | None = None
    id: uuid.UUID
    media_id: uuid.UUID
    task: str
    model_key: str
    status: str
    error_code: str | None
    params: dict[str, Any]
    device: str | None
    timings: dict[str, Any] | None
    summary: dict[str, Any] | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None

    @classmethod
    def of(cls, job: AnalysisJob) -> "AnalysisItem":
        return cls(
            id=job.id,
            profile_id=job.profile_id,
            retry_of_id=job.retry_of_id,
            media_id=job.media_asset_id,
            task=job.task,
            model_key=job.model_key,
            status=job.status,
            error_code=job.error_code,
            params=job.params,
            device=job.device,
            timings=job.timings,
            summary=job.summary,
            created_at=job.created_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
        )


class AnalysisPage(BaseModel):
    items: list[AnalysisItem]
    next_cursor: str | None


class DetectionItem(BaseModel):
    ordinal: int
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def of(cls, detection: Detection) -> "DetectionItem":
        return cls(
            ordinal=detection.ordinal,
            class_id=detection.class_id,
            class_name=detection.class_name,
            confidence=detection.confidence,
            x1=detection.x1,
            y1=detection.y1,
            x2=detection.x2,
            y2=detection.y2,
        )


class DetectionPage(BaseModel):
    items: list[DetectionItem]
    next_cursor: str | None
