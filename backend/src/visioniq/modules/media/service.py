"""Media operations: upload, read, list and delete, scoped to the session's workspace.

**PostgreSQL decides what exists** (ADR-0012, point 5), and a row never points at a missing
object:

- *Upload:* the cleaned image is written first (atomically), then the row is inserted. If the
  insert fails, the transaction is rolled back and the object deleted. If the commit itself fails,
  the outcome is unknown (the row may exist), so the object is kept; if no row exists, the
  clean-up task removes it later (:mod:`.cleanup`).
- *Delete:* the row is deleted and committed first, then the object. If the object cannot be
  deleted, it is an orphan for the clean-up task, never a dangling row.

Logs carry identifiers, sizes and reason codes, never file names or image content.
"""

import asyncio
import functools
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Final

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from visioniq.core.errors import NotFoundError, ServiceUnavailableError, StorageUnavailableError
from visioniq.core.ids import uuid7
from visioniq.core.logging import get_logger
from visioniq.core.pagination import Cursor, decode_cursor, encode_cursor
from visioniq.modules.identity.workspaces import WorkspaceScope
from visioniq.modules.media.errors import (
    CursorInvalidError,
    UploadTimeoutError,
    UploadTooLargeError,
)
from visioniq.modules.media.filenames import display_name
from visioniq.modules.media.images import ImageFormat, PreparedImage, prepare_image
from visioniq.modules.media.models import MediaAsset
from visioniq.modules.media.repository import MediaRepository
from visioniq.modules.media.resources import MediaResources
from visioniq.storage.base import InsufficientStorageError, StorageError
from visioniq.storage.keys import InvalidStorageKeyError, StorageKey, media_original_key

logger = get_logger(__name__)

# How long an upload waits for a free slot before the API answers 503.
UPLOAD_SLOT_WAIT_S: Final = 10.0
# The whole body must arrive within this time (20 MiB at about 1.4 Mbit/s): a slow client cannot
# hold an upload slot indefinitely.
UPLOAD_BODY_TIMEOUT_S: Final = 120.0


@dataclass(frozen=True, slots=True)
class UploadRequest:
    declared: ImageFormat
    file_name: str | None


@dataclass(frozen=True, slots=True)
class UploadResult:
    asset: MediaAsset
    created: bool  # False: identical content was already stored in this workspace


@dataclass(frozen=True, slots=True)
class MediaPageResult:
    items: list[MediaAsset]
    next_cursor: str | None


def parse_media_id(value: str) -> uuid.UUID | None:
    """A client-supplied media ID, or ``None`` if it cannot name any item (answered like an
    unknown one: 404, never a validation error that echoes it)."""
    try:
        return uuid.UUID(value)
    except ValueError:
        return None


async def read_body(chunks: AsyncIterable[bytes], *, max_bytes: int, timeout_s: float) -> bytes:
    """The request body, refused as soon as it exceeds ``max_bytes`` (413) or takes longer than
    ``timeout_s`` (408). Nothing beyond the limit is ever held in memory."""
    body = bytearray()
    try:
        async with asyncio.timeout(timeout_s):
            async for chunk in chunks:
                body += chunk
                if len(body) > max_bytes:
                    raise UploadTooLargeError(max_bytes)
    except TimeoutError:
        raise UploadTimeoutError from None
    return bytes(body)


def _unavailable(event: str, exc: StorageError, **fields: object) -> StorageUnavailableError:
    if isinstance(exc, InsufficientStorageError):
        logger.warning("media_storage_low_space", **fields)
    else:
        logger.error(event, operation=exc.operation, reason=exc.reason, **fields)
    return StorageUnavailableError()


@dataclass(frozen=True)
class ArchiveFormat:
    extension: str = "zip"
    value: str = "application/zip"


@dataclass(frozen=True)
class PreparedClip:
    data: bytes
    sha256: bytes
    width: int
    height: int
    duration: float
    orientation: None = None
    format: ArchiveFormat = ArchiveFormat()
    metadata: dict[str, object] | None = None

    @property
    def size_bytes(self) -> int:
        return len(self.data)


class MediaService:
    async def upload_container(
        self, scope: WorkspaceScope, body: AsyncIterable[bytes], mime: str, name: str | None
    ) -> UploadResult:
        from visioniq.modules.media.container_routes import inspect_container

        async with self._upload_slot():
            data = await read_body(
                body, max_bytes=self._media.max_video_bytes, timeout_s=UPLOAD_BODY_TIMEOUT_S
            )
            clip = await self._in_executor(inspect_container, data, mime)
            try:
                await self._in_executor(self._media.storage.ensure_capacity, clip.size_bytes)
            except StorageError as exc:
                raise _unavailable("media_storage_failed", exc) from None
            return await self._store(
                scope, clip, display_name(name, fallback="clip." + clip.format.extension)
            )

    async def upload_clip(
        self, scope: WorkspaceScope, clip: PreparedClip, name: str
    ) -> UploadResult:
        async with self._upload_slot():
            await self._in_executor(self._media.storage.ensure_capacity, clip.size_bytes)
            return await self._store(scope, clip, display_name(name, fallback="video.webm"))

    def __init__(self, session: AsyncSession, media: MediaResources) -> None:
        self._session = session
        self._media = media
        self._repository = MediaRepository(session)

    # ── upload ────────────────────────────────────────────────

    async def upload(
        self, scope: WorkspaceScope, request: UploadRequest, body: AsyncIterable[bytes]
    ) -> UploadResult:
        media = self._media
        async with self._upload_slot():
            try:
                await self._in_executor(media.storage.ensure_capacity, media.max_image_bytes)
            except StorageError as exc:
                raise _unavailable("media_storage_failed", exc) from None
            data = await read_body(
                body, max_bytes=media.max_image_bytes, timeout_s=UPLOAD_BODY_TIMEOUT_S
            )
            image = await self._in_executor(
                functools.partial(
                    prepare_image, data, request.declared, max_pixels=media.max_image_pixels
                )
            )
            if image.metadata_problem is not None:
                # ADR-0012: an unreadable EXIF block is removed whole; the upload is accepted.
                logger.info("media_metadata_unreadable", reason=image.metadata_problem)
            name = display_name(request.file_name, fallback=f"image.{image.format.extension}")
            return await self._store(scope, image, name)

    async def _store(
        self, scope: WorkspaceScope, image: PreparedImage | PreparedClip, name: str
    ) -> UploadResult:
        existing = await self._repository.find_by_sha256(scope, image.sha256)
        if existing is not None:
            logger.info("media_upload_duplicate", media_id=str(existing.id))
            return UploadResult(existing, created=False)

        media_id = uuid7()
        key = media_original_key(scope.workspace_id, media_id, image.format.extension)
        try:
            await self._in_executor(
                functools.partial(
                    self._media.storage.write,
                    key,
                    (image.data,),
                    max_bytes=64 * 1024**2
                    if isinstance(image, PreparedClip)
                    else self._media.max_image_bytes,
                )
            )
        except StorageError as exc:
            raise _unavailable("media_storage_failed", exc, media_id=str(media_id)) from None

        asset = MediaAsset(
            id=media_id,
            workspace_id=scope.workspace_id,
            storage_key=str(key),
            content_type=image.format.value,
            size_bytes=image.size_bytes,
            sha256=image.sha256,
            width=image.width,
            height=image.height,
            orientation=image.orientation,
            display_name=name,
            duration=getattr(image, "duration", None),
            video_info=image.metadata if isinstance(image, PreparedClip) else None,
        )
        self._session.add(asset)
        try:
            await self._session.flush()
        except IntegrityError:
            # Most likely the same content uploaded concurrently: keep the item that won.
            await self._session.rollback()
            await self._discard(key, media_id)
            winner = await self._repository.find_by_sha256(scope, image.sha256)
            if winner is None:
                raise
            logger.info("media_upload_duplicate", media_id=str(winner.id))
            return UploadResult(winner, created=False)
        except BaseException:
            await self._session.rollback()
            await self._discard(key, media_id)
            raise
        try:
            await self._session.commit()
        except BaseException:
            # The row may or may not exist now: keep the object (the clean-up task removes it if
            # no row refers to it), so a committed row never points at a missing object.
            logger.error("media_commit_outcome_unknown", media_id=str(media_id))
            raise
        logger.info(
            "media_uploaded",
            media_id=str(media_id),
            content_type=image.format.value,
            size_bytes=image.size_bytes,
            width=image.width,
            height=image.height,
        )
        return UploadResult(asset, created=True)

    async def _discard(self, key: StorageKey, media_id: uuid.UUID) -> None:
        """Best effort: an object that cannot be removed is left for the clean-up task."""
        try:
            await asyncio.to_thread(self._media.storage.delete, key)
        except StorageError as exc:
            logger.warning("media_object_cleanup_failed", media_id=str(media_id), reason=exc.reason)

    @asynccontextmanager
    async def _upload_slot(self) -> AsyncIterator[None]:
        slots = self._media.upload_slots
        try:
            async with asyncio.timeout(UPLOAD_SLOT_WAIT_S):
                await slots.acquire()
        except TimeoutError:
            logger.warning("media_upload_capacity_reached")
            raise ServiceUnavailableError(
                "Too many uploads are in progress. Please try again in a moment."
            ) from None
        try:
            yield
        finally:
            slots.release()

    async def _in_executor[T](self, function: Callable[..., T], *args: object) -> T:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._media.executor, function, *args)

    # ── read, list, delete ────────────────────────────────────

    async def get(self, scope: WorkspaceScope, media_id: str) -> MediaAsset:
        parsed = parse_media_id(media_id)
        asset = await self._repository.get(scope, parsed) if parsed is not None else None
        if asset is None:
            raise NotFoundError
        return asset

    async def list(
        self,
        scope: WorkspaceScope,
        *,
        limit: int,
        cursor: str | None,
        kind: str | None = None,
        q: str | None = None,
    ) -> MediaPageResult:
        after = None
        if cursor is not None:
            after = decode_cursor(cursor)
            if after is None:
                raise CursorInvalidError
        rows = await self._repository.page(scope, limit=limit + 1, after=after, kind=kind, q=q)
        items = rows[:limit]
        next_cursor = None
        if len(rows) > limit:
            last = items[-1]
            next_cursor = encode_cursor(Cursor(created_at=last.created_at, id=last.id))
        return MediaPageResult(items=items, next_cursor=next_cursor)

    async def delete(self, scope: WorkspaceScope, media_id: str) -> None:
        parsed = parse_media_id(media_id)
        key = await self._repository.delete(scope, parsed) if parsed is not None else None
        if parsed is None or key is None:
            raise NotFoundError
        await self._session.commit()
        logger.info("media_deleted", media_id=str(parsed))
        try:
            removed = await asyncio.to_thread(self._media.storage.delete, StorageKey(key))
        except (StorageError, InvalidStorageKeyError) as exc:
            reason = exc.reason if isinstance(exc, StorageError) else "invalid_key"
            logger.warning("media_object_delete_failed", media_id=str(parsed), reason=reason)
            return
        if not removed:
            logger.warning("media_object_missing", media_id=str(parsed))
