"""Analysis operations for API requests, scoped to the session's workspace (ADR-0013).

- **Submit** (decision 3): in one transaction, the media item must belong to the workspace, the
  model must be enabled, and the workspace must be below its unfinished-job limit, counted under
  a lock on the workspace row so that concurrent submissions cannot exceed it. The job is inserted
  ``queued`` and committed; **only then** is the message sent. If sending fails, the job becomes
  ``failed`` (``queue_unavailable``) and the request answers 503.
- **Cancel** (decision 7): ``queued`` -> ``cancelled``; ``running`` -> ``cancelling`` (the worker
  finishes it); ``cancelling`` stays; finished -> 409. A lost compare-and-set race re-reads and
  decides again.
- Reads never load a row of another workspace: a foreign or unknown ID is "not found".
"""

import asyncio
import base64
import binascii
import uuid
from dataclasses import dataclass
from typing import Final

from sqlalchemy import func, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from visioniq.core.config import Settings
from visioniq.core.errors import AppError, NotFoundError, ServiceUnavailableError
from visioniq.core.ids import uuid7
from visioniq.core.limits import check_job_capacity
from visioniq.core.logging import get_logger
from visioniq.core.pagination import Cursor, decode_cursor, encode_cursor
from visioniq.modules.analysis import statements
from visioniq.modules.analysis.detectors import enabled_models
from visioniq.modules.analysis.errors import (
    ActiveJobLimitError,
    AnalysisFinishedError,
    ModelNotAvailableError,
)
from visioniq.modules.analysis.models import AnalysisJob, Detection
from visioniq.modules.analysis.queue import SEND_TIMEOUT_S, JobQueue, QueueUnavailableError
from visioniq.modules.analysis.schemas import CreateAnalysisRequest
from visioniq.modules.analysis.states import UNFINISHED, JobError, JobStatus
from visioniq.modules.identity.models import Workspace
from visioniq.modules.identity.workspaces import WorkspaceScope
from visioniq.modules.media.errors import CursorInvalidError
from visioniq.modules.media.repository import MediaRepository

logger = get_logger(__name__)

_CANCEL_ATTEMPTS: Final = 3


@dataclass(frozen=True, slots=True)
class Page[T]:
    items: list[T]
    next_cursor: str | None


def parse_id(value: str) -> uuid.UUID | None:
    try:
        return uuid.UUID(value)
    except ValueError:
        return None


def _encode_ordinal(ordinal: int) -> str:
    return base64.urlsafe_b64encode(f"d{ordinal}".encode()).rstrip(b"=").decode()


def _decode_ordinal(value: str) -> int | None:
    try:
        text = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4)).decode("ascii")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    if not text.startswith("d") or not text[1:].isdigit() or len(text) > 12:
        return None
    ordinal = int(text[1:])
    return ordinal if _encode_ordinal(ordinal) == value else None


class AnalysisService:
    def __init__(self, session: AsyncSession, queue: JobQueue, settings: Settings) -> None:
        self._session = session
        self._queue = queue
        self._settings = settings

    # ── submit ────────────────────────────────────────────────

    async def submit(
        self,
        scope: WorkspaceScope,
        request: CreateAnalysisRequest,
        *,
        retry_of_id: uuid.UUID | None = None,
    ) -> AnalysisJob:
        if request.model_key not in enabled_models(self._settings):
            raise ModelNotAvailableError
        session = self._session
        media = await MediaRepository(session).get(scope, request.media_id)
        if media is None or media.duration is not None:
            raise NotFoundError
        # Serialises submissions per workspace: the count below sees every committed job.
        await session.execute(
            select(Workspace.id).where(Workspace.id == scope.workspace_id).with_for_update()
        )
        unfinished = await session.scalar(
            select(func.count())
            .select_from(AnalysisJob)
            .where(
                scope.where(AnalysisJob.workspace_id),
                AnalysisJob.status.in_([status.value for status in UNFINISHED]),
            )
        )
        if (unfinished or 0) >= self._settings.max_active_jobs_per_workspace:
            await session.rollback()
            raise ActiveJobLimitError
        try:
            await check_job_capacity(session, self._settings)
        except AppError:
            await session.rollback()
            raise
        job = AnalysisJob(
            id=uuid7(),
            retry_of_id=retry_of_id,
            workspace_id=scope.workspace_id,
            media_asset_id=media.id,
            task=request.task,
            model_key=request.model_key,
            status=JobStatus.QUEUED.value,
            params=request.params.model_dump(),
        )
        session.add(job)
        await session.commit()
        try:
            await asyncio.wait_for(asyncio.to_thread(self._queue.send, job.id), SEND_TIMEOUT_S)
        except (QueueUnavailableError, TimeoutError) as exc:
            await session.execute(
                statements.transition(
                    job.id, [JobStatus.QUEUED], JobStatus.FAILED, error=JobError.QUEUE_UNAVAILABLE
                )
            )
            await session.commit()
            logger.error("job_enqueue_failed", job_id=str(job.id), error_type=type(exc).__name__)
            raise ServiceUnavailableError from None
        logger.info("job_submitted", job_id=str(job.id), model_key=job.model_key)
        return job

    # ── read ──────────────────────────────────────────────────

    async def _find(self, scope: WorkspaceScope, job_id: str) -> AnalysisJob:
        parsed = parse_id(job_id)
        job = (
            await self._session.scalar(
                select(AnalysisJob)
                .where(AnalysisJob.id == parsed, scope.where(AnalysisJob.workspace_id))
                .execution_options(populate_existing=True)
            )
            if parsed is not None
            else None
        )
        if job is None:
            raise NotFoundError
        return job

    async def get(self, scope: WorkspaceScope, job_id: str) -> AnalysisJob:
        return await self._find(scope, job_id)

    async def list(
        self,
        scope: WorkspaceScope,
        *,
        limit: int,
        cursor: str | None,
        status: JobStatus | None,
        task: str | None = None,
        model_key: str | None = None,
        profile_id: uuid.UUID | None = None,
        media_id: uuid.UUID | None = None,
        q: str | None = None,
    ) -> Page[AnalysisJob]:
        after: Cursor | None = None
        if cursor is not None:
            after = decode_cursor(cursor)
            if after is None:
                raise CursorInvalidError
        query = select(AnalysisJob).where(scope.where(AnalysisJob.workspace_id))
        if profile_id:
            query = query.where(AnalysisJob.profile_id == profile_id)
        if task:
            query = query.where(AnalysisJob.task == task)
        if model_key:
            query = query.where(AnalysisJob.model_key == model_key)
        if media_id:
            query = query.where(AnalysisJob.media_asset_id == media_id)
        if q:
            from visioniq.modules.media.models import MediaAsset

            query = query.join(MediaAsset, MediaAsset.id == AnalysisJob.media_asset_id).where(
                scope.where(MediaAsset.workspace_id),
                MediaAsset.display_name.icontains(q, autoescape=True),
            )
        if status is not None:
            query = query.where(AnalysisJob.status == status.value)
        if after is not None:
            query = query.where(
                tuple_(AnalysisJob.created_at, AnalysisJob.id) < tuple_(after.created_at, after.id)
            )
        rows = list(
            await self._session.scalars(
                query.order_by(AnalysisJob.created_at.desc(), AnalysisJob.id.desc()).limit(
                    limit + 1
                )
            )
        )
        items = rows[:limit]
        next_cursor = (
            encode_cursor(Cursor(items[-1].created_at, items[-1].id)) if len(rows) > limit else None
        )
        return Page(items=items, next_cursor=next_cursor)

    async def detections(
        self, scope: WorkspaceScope, job_id: str, *, limit: int, cursor: str | None
    ) -> Page[Detection]:
        job = await self._find(scope, job_id)
        after = -1
        if cursor is not None:
            decoded = _decode_ordinal(cursor)
            if decoded is None:
                raise CursorInvalidError
            after = decoded
        rows = list(
            await self._session.scalars(
                select(Detection)
                .where(Detection.job_id == job.id, Detection.ordinal > after)
                .order_by(Detection.ordinal)
                .limit(limit + 1)
            )
        )
        items = rows[:limit]
        next_cursor = _encode_ordinal(items[-1].ordinal) if len(rows) > limit else None
        return Page(items=items, next_cursor=next_cursor)

    # ── cancel ────────────────────────────────────────────────

    async def cancel(self, scope: WorkspaceScope, job_id: str) -> AnalysisJob:
        for _ in range(_CANCEL_ATTEMPTS):
            job = await self._find(scope, job_id)
            status = JobStatus(job.status)
            if status is JobStatus.CANCELLING:
                return job
            if status is JobStatus.QUEUED:
                statement = statements.transition(job.id, [status], JobStatus.CANCELLED)
            elif status is JobStatus.RUNNING:
                statement = statements.transition(job.id, [status], JobStatus.CANCELLING)
            else:
                raise AnalysisFinishedError
            won = (await self._session.execute(statement)).first()
            await self._session.commit()
            if won is not None:
                logger.info("job_cancel_requested", job_id=str(job.id), from_status=status.value)
                return await self._find(scope, job_id)
        raise AnalysisFinishedError  # it kept changing under us: by now it has finished


def _csv_cell(value: object) -> object:
    """Spreadsheet formula injection: text starting with = + - @ (or a control character) is
    prefixed with an apostrophe. Class names come from model registries, but stay careful."""
    if isinstance(value, str) and (
        value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@"))
    ):
        return "'" + value
    if isinstance(value, float):
        return round(value, 6)
    return value
