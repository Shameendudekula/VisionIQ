"""Queries on ``media_assets``. Every query a request makes is scoped to its workspace
(:meth:`WorkspaceScope.where`), so a row from another workspace is never loaded: it is simply
"not found". Only :meth:`MediaRepository.existing_ids`, used by the clean-up task, is unscoped."""

import uuid
from collections.abc import Collection

from sqlalchemy import delete, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from visioniq.core.pagination import Cursor
from visioniq.modules.identity.workspaces import WorkspaceScope
from visioniq.modules.media.models import MediaAsset


class MediaRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, scope: WorkspaceScope, media_id: uuid.UUID) -> MediaAsset | None:
        return await self._session.scalar(
            select(MediaAsset).where(
                MediaAsset.id == media_id, scope.where(MediaAsset.workspace_id)
            )
        )

    async def find_by_sha256(self, scope: WorkspaceScope, digest: bytes) -> MediaAsset | None:
        return await self._session.scalar(
            select(MediaAsset).where(
                MediaAsset.sha256 == digest, scope.where(MediaAsset.workspace_id)
            )
        )

    async def page(
        self,
        scope: WorkspaceScope,
        *,
        limit: int,
        after: Cursor | None,
        kind: str | None = None,
        q: str | None = None,
    ) -> list[MediaAsset]:
        """Newest first; ``after`` continues from the last item of the previous page."""
        query = select(MediaAsset).where(scope.where(MediaAsset.workspace_id))
        if kind:
            query = query.where(
                MediaAsset.duration.is_not(None)
                if kind == "video"
                else MediaAsset.duration.is_(None)
            )
        if q:
            query = query.where(MediaAsset.display_name.icontains(q, autoescape=True))
        if after is not None:
            query = query.where(
                tuple_(MediaAsset.created_at, MediaAsset.id) < tuple_(after.created_at, after.id)
            )
        query = query.order_by(MediaAsset.created_at.desc(), MediaAsset.id.desc()).limit(limit)
        return list(await self._session.scalars(query))

    async def delete(self, scope: WorkspaceScope, media_id: uuid.UUID) -> str | None:
        """Remove dependent profiles before a media cascade can erase their reference links."""
        locked = await self._session.scalar(
            select(MediaAsset.id)
            .where(MediaAsset.id == media_id, scope.where(MediaAsset.workspace_id))
            .with_for_update()
        )
        if not locked:
            return None
        from sqlalchemy import or_

        from visioniq.modules.analysis.models import AnalysisJob, AnomalyProfile

        await self._session.execute(
            delete(AnomalyProfile)
            .where(
                scope.where(AnomalyProfile.workspace_id),
                or_(
                    AnomalyProfile.media_ids.contains([str(media_id)]),
                    AnomalyProfile.id.in_(
                        select(AnalysisJob.profile_id).where(
                            scope.where(AnalysisJob.workspace_id),
                            AnalysisJob.task == "anomaly_fit",
                            AnalysisJob.params["media_ids"].contains([str(media_id)]),
                        )
                    ),
                ),
            )
            .execution_options(synchronize_session=False)
        )
        result = await self._session.execute(
            delete(MediaAsset)
            .where(MediaAsset.id == media_id, scope.where(MediaAsset.workspace_id))
            .returning(MediaAsset.storage_key)
            .execution_options(synchronize_session=False)
        )
        return result.scalar_one_or_none()

    async def existing_ids(self, ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
        """Which of ``ids`` still have a row, in any workspace (clean-up only)."""
        if not ids:
            return set()
        return set(await self._session.scalars(select(MediaAsset.id).where(MediaAsset.id.in_(ids))))
