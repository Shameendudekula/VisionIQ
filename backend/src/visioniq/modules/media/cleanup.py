"""Clean-up of storage left behind by failures (ADR-0012, point 5).

- **Orphaned objects:** an original whose row does not exist. They arise when deleting an object
  fails after its row was deleted, or when an upload's commit failed with an unknown outcome.
  Only objects older than ``older_than`` are considered, so an upload that has written its object
  but not yet committed its row is never touched.
- **Temporary files** older than ``older_than``, left by interrupted writes.

The function is complete and tested; **it is not scheduled yet**. The periodic task arrives with
the job infrastructure (batch B9), which adds the first Celery tasks.
"""

import asyncio
import itertools
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Final

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from visioniq.core.logging import get_logger
from visioniq.modules.media.repository import MediaRepository
from visioniq.storage.base import StorageBackend
from visioniq.storage.keys import StorageKey, parse_media_original_key

logger = get_logger(__name__)

DEFAULT_MIN_AGE: Final = timedelta(hours=1)
_BATCH: Final = 500


@dataclass(frozen=True, slots=True)
class CleanupReport:
    orphans_removed: int
    temporary_files_removed: int


def _old_originals(storage: StorageBackend, cutoff: datetime) -> list[tuple[StorageKey, uuid.UUID]]:
    found: list[tuple[StorageKey, uuid.UUID]] = []
    for key, info in storage.iter_objects():
        ids = parse_media_original_key(key)
        if ids is not None and info.modified_at < cutoff:
            found.append((key, ids.media_id))
    return found


async def remove_orphaned_media(
    session_factory: async_sessionmaker[AsyncSession],
    storage: StorageBackend,
    *,
    older_than: timedelta = DEFAULT_MIN_AGE,
    now: datetime | None = None,
) -> CleanupReport:
    cutoff = (now or datetime.now(UTC)) - older_than
    candidates = await asyncio.to_thread(_old_originals, storage, cutoff)
    removed = 0
    for batch in itertools.batched(candidates, _BATCH):
        async with session_factory() as session:
            known = await MediaRepository(session).existing_ids([media_id for _, media_id in batch])
        for key, media_id in batch:
            if media_id in known:
                continue
            if await asyncio.to_thread(storage.delete, key):
                removed += 1
                logger.info("media_orphan_removed", media_id=str(media_id))
    temporary = await asyncio.to_thread(storage.remove_stale_temporary_files, older_than)
    if temporary:
        logger.info("media_temporary_files_removed", count=temporary)
    return CleanupReport(orphans_removed=removed, temporary_files_removed=temporary)
