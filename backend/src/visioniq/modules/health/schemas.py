from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class CheckStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


class ComponentCheck(BaseModel):
    status: CheckStatus
    latency_ms: float | None = Field(
        default=None, description="Time the check took, when it completed."
    )
    detail: str | None = Field(
        default=None,
        description="Safe, generic failure reason (e.g. 'unavailable', 'timed out'). "
        "Exception details are logged server-side only.",
    )


class LivenessResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadinessResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    version: str
    checked_at: datetime
    checks: dict[str, ComponentCheck]
