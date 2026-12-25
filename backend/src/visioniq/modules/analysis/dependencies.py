"""FastAPI dependencies for analysis routes."""

from typing import Annotated, cast

from fastapi import Depends, Request

from visioniq.api.deps import DbSessionDep, SettingsDep
from visioniq.modules.analysis.queue import JobQueue
from visioniq.modules.analysis.service import AnalysisService


def get_job_queue(request: Request) -> JobQueue:
    return cast(JobQueue, request.app.state.analysis_queue)


JobQueueDep = Annotated[JobQueue, Depends(get_job_queue)]


def get_analysis_service(
    session: DbSessionDep, queue: JobQueueDep, settings: SettingsDep
) -> AnalysisService:
    return AnalysisService(session, queue, settings)


AnalysisServiceDep = Annotated[AnalysisService, Depends(get_analysis_service)]
