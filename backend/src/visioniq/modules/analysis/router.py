"""``/api/v1/analyses`` routes (docs/api-design.md#analyses; ADR-0013).

Every route acts in the session's workspace (``CurrentWorkspaceDep``): without a session 401; an
analysis of another workspace is the same 404 as an unknown or malformed ID. ``POST`` routes need
the CSRF header. Request bodies are limited to 16 KiB and forbid unknown fields.
"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request, Response, status
from sqlalchemy import select

from visioniq.api.deps import DbSessionDep, ResourcesDep, SettingsDep
from visioniq.core.limits import check_runtime_allowance
from visioniq.core.pagination import CURSOR_MAX_LENGTH, DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE
from visioniq.core.security.cookies import no_store
from visioniq.modules.analysis.dependencies import AnalysisServiceDep
from visioniq.modules.analysis.schemas import (
    AnalysisItem,
    AnalysisPage,
    CreateAnalysisRequest,
    DetectionItem,
    DetectionPage,
)
from visioniq.modules.analysis.states import JobStatus
from visioniq.modules.identity.dependencies import CurrentWorkspaceDep
from visioniq.modules.media.models import MediaAsset

router = APIRouter(prefix="/analyses", tags=["analyses"])

MAX_DETECTIONS_PAGE = 500


@router.post("", status_code=status.HTTP_202_ACCEPTED, summary="Submit an analysis")
async def submit_analysis(
    body: CreateAnalysisRequest,
    request: Request,
    response: Response,
    scope: CurrentWorkspaceDep,
    service: AnalysisServiceDep,
    settings: SettingsDep,
    resources: ResourcesDep,
) -> AnalysisItem:
    """202 with the ``queued`` job. 404 for a media item that is not in this workspace;
    422 ``model_not_available``; 429 ``active_job_limit`` (no ``Retry-After``); 503 when the job
    could not be queued (the job is then recorded as ``failed``, ``queue_unavailable``)."""
    no_store(response)
    await check_runtime_allowance(resources.redis, settings)
    job = await service.submit(scope, body)
    response.headers["Location"] = f"{request.url.path}/{job.id}"
    return AnalysisItem.of(job)


@router.get("", summary="List analyses, newest first")
async def list_analyses(
    response: Response,
    scope: CurrentWorkspaceDep,
    service: AnalysisServiceDep,
    db: DbSessionDep,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
    cursor: Annotated[str | None, Query(max_length=CURSOR_MAX_LENGTH)] = None,
    task: str | None = None,
    model_key: str | None = None,
    profile_id: UUID | None = None,
    media_id: UUID | None = None,
    q: Annotated[str | None, Query(max_length=255)] = None,
    status_filter: Annotated[JobStatus | None, Query(alias="status")] = None,
) -> AnalysisPage:
    no_store(response)
    page = await service.list(
        scope,
        limit=limit,
        cursor=cursor,
        status=status_filter,
        task=task,
        model_key=model_key,
        profile_id=profile_id,
        media_id=media_id,
        q=q,
    )
    names = dict(
        (
            await db.execute(
                select(MediaAsset.id, MediaAsset.display_name).where(
                    scope.where(MediaAsset.workspace_id),
                    MediaAsset.id.in_([j.media_asset_id for j in page.items]),
                )
            )
        ).all()
    )
    return AnalysisPage(
        items=[
            AnalysisItem.of(job).model_copy(update={"media_name": names.get(job.media_asset_id)})
            for job in page.items
        ],
        next_cursor=page.next_cursor,
    )


@router.get("/{analysis_id}", summary="Analysis status, timings and summary")
async def read_analysis(
    analysis_id: str, response: Response, scope: CurrentWorkspaceDep, service: AnalysisServiceDep
) -> AnalysisItem:
    no_store(response)
    return AnalysisItem.of(await service.get(scope, analysis_id))


@router.post(
    "/{analysis_id}/cancel", status_code=status.HTTP_202_ACCEPTED, summary="Request cancellation"
)
async def cancel_analysis(
    analysis_id: str, response: Response, scope: CurrentWorkspaceDep, service: AnalysisServiceDep
) -> AnalysisItem:
    """``queued`` becomes ``cancelled``; ``running`` becomes ``cancelling`` (the worker stops at
    its next stage boundary); ``cancelling`` is unchanged; a finished analysis is 409."""
    no_store(response)
    return AnalysisItem.of(await service.cancel(scope, analysis_id))


@router.get("/{analysis_id}/detections", summary="Detections of an analysis")
async def list_detections(
    analysis_id: str,
    response: Response,
    scope: CurrentWorkspaceDep,
    service: AnalysisServiceDep,
    limit: Annotated[int, Query(ge=1, le=MAX_DETECTIONS_PAGE)] = 100,
    cursor: Annotated[str | None, Query(max_length=CURSOR_MAX_LENGTH)] = None,
) -> DetectionPage:
    """In order of decreasing confidence (``ordinal``). Empty until the analysis succeeds."""
    no_store(response)
    page = await service.detections(scope, analysis_id, limit=limit, cursor=cursor)
    return DetectionPage(
        items=[DetectionItem.of(d) for d in page.items], next_cursor=page.next_cursor
    )
