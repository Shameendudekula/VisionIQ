from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from visioniq.api.deps import ResourcesDep
from visioniq.modules.health.schemas import LivenessResponse, ReadinessResponse
from visioniq.modules.health.service import ReadinessService

router = APIRouter(prefix="/health", tags=["health"])


def get_readiness_service(resources: ResourcesDep) -> ReadinessService:
    return ReadinessService(
        engine=resources.engine,
        redis=resources.redis,
        media_root=resources.settings.media_root,
        timeout_s=resources.settings.health_check_timeout_s,
    )


@router.get("/live", summary="Liveness probe")
async def live() -> LivenessResponse:
    """The process is running and serving HTTP. Deliberately checks no dependencies, so a database
    outage does not cause orchestrators to restart healthy API processes."""
    return LivenessResponse()


@router.get(
    "/ready",
    summary="Readiness probe",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
async def ready(
    response: Response,
    service: Annotated[ReadinessService, Depends(get_readiness_service)],
) -> ReadinessResponse:
    """Checks PostgreSQL, Redis and media storage. 200 when all pass, otherwise 503 with the
    per-component report."""
    report = await service.check()
    response.headers["Cache-Control"] = "no-store"
    if report.status != "ok":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return report
