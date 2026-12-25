"""``/api/v1/media`` routes (contracts in docs/api-design.md#media; ADR-0012, ADR-0013).

Every route acts in the session's workspace (``CurrentWorkspaceDep``): without a session the
answer is 401 before anything else is looked at (an upload's body is never read), and an item of
another workspace is the same ``404`` as an unknown one.

An upload is the raw image as the request body, not multipart::

    POST /api/v1/media
    Content-Type: image/jpeg | image/png | image/webp
    Content-Disposition: attachment; filename*=UTF-8''photo.jpg   (optional)

``201`` with the new item; ``200`` with the existing item when this workspace already stores
identical content (after metadata removal).
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request, Response, status
from starlette.datastructures import Headers
from starlette.requests import ClientDisconnect

from visioniq.core.errors import AppError
from visioniq.core.logging import get_logger
from visioniq.core.pagination import CURSOR_MAX_LENGTH, DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE
from visioniq.core.security.cookies import no_store
from visioniq.modules.identity.dependencies import CurrentWorkspaceDep
from visioniq.modules.media.dependencies import MediaResourcesDep, MediaServiceDep
from visioniq.modules.media.errors import (
    FileNameInvalidError,
    UnsupportedMediaTypeError,
    UploadTooLargeError,
)
from visioniq.modules.media.filenames import FileNameError, file_name_from_header
from visioniq.modules.media.images import parse_declared_type
from visioniq.modules.media.schemas import MediaItem, MediaPage
from visioniq.modules.media.service import UploadRequest

logger = get_logger(__name__)

router = APIRouter(prefix="/media", tags=["media"])


class UploadAbortedError(AppError):
    """The client went away mid-upload; nobody reads this answer."""

    status_code = 400
    code = "upload_incomplete"
    message = "The upload was interrupted."


def _declares_more_than(headers: Headers, max_bytes: int) -> bool:
    for value in headers.getlist("content-length"):
        try:
            if int(value) > max_bytes:
                return True
        except ValueError:
            continue  # the body is counted as it arrives anyway
    return False


_RAW_IMAGE_BODY = {
    "required": True,
    "content": {
        media_type: {"schema": {"type": "string", "format": "binary"}}
        for media_type in ("image/jpeg", "image/png", "image/webp")
    },
}


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    summary="Upload an image",
    responses={200: {"model": MediaItem, "description": "Identical content already stored"}},
    openapi_extra={"requestBody": _RAW_IMAGE_BODY},
)
async def upload_media(
    request: Request,
    response: Response,
    scope: CurrentWorkspaceDep,
    service: MediaServiceDep,
    media: MediaResourcesDep,
) -> MediaItem:
    """413 ``payload_too_large`` (declared or streamed size), 415 ``unsupported_media_type`` /
    ``media_type_mismatch``, 422 ``image_invalid`` / ``image_too_many_pixels`` /
    ``file_name_invalid``, 408 ``request_timeout``, 503 when storage or upload capacity is
    unavailable. Checked in that order before the body is read: type, declared size, file name."""
    no_store(response)
    declared = parse_declared_type(request.headers.get("content-type"))
    if declared is None:
        raise UnsupportedMediaTypeError
    if _declares_more_than(request.headers, media.max_image_bytes):
        raise UploadTooLargeError(media.max_image_bytes)
    try:
        file_name = file_name_from_header(request.headers.get("content-disposition"))
    except FileNameError:
        raise FileNameInvalidError from None
    try:
        result = await service.upload(
            scope, UploadRequest(declared=declared, file_name=file_name), request.stream()
        )
    except ClientDisconnect:
        logger.info("media_upload_aborted")
        raise UploadAbortedError from None
    if result.created:
        response.headers["Location"] = f"{request.url.path}/{result.asset.id}"
    else:
        response.status_code = status.HTTP_200_OK
    return MediaItem.of(result.asset)


@router.get("", summary="List media, newest first")
async def list_media(
    response: Response,
    scope: CurrentWorkspaceDep,
    service: MediaServiceDep,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
    cursor: Annotated[str | None, Query(max_length=CURSOR_MAX_LENGTH)] = None,
    kind: Literal["image", "video"] | None = None,
    q: Annotated[str | None, Query(max_length=255)] = None,
) -> MediaPage:
    """Keyset pagination: pass ``next_cursor`` back as ``cursor``; ``null`` on the last page.
    422 ``cursor_invalid`` for a cursor this API did not produce."""
    no_store(response)
    page = await service.list(scope, limit=limit, cursor=cursor, kind=kind, q=q)
    return MediaPage(
        items=[MediaItem.of(item) for item in page.items], next_cursor=page.next_cursor
    )


@router.get("/{media_id}", summary="Media metadata")
async def read_media(
    media_id: str, response: Response, scope: CurrentWorkspaceDep, service: MediaServiceDep
) -> MediaItem:
    """404 for an unknown, malformed or foreign identifier alike."""
    no_store(response)
    return MediaItem.of(await service.get(scope, media_id))


@router.delete("/{media_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete media")
async def delete_media(
    media_id: str, scope: CurrentWorkspaceDep, service: MediaServiceDep
) -> Response:
    """Deletes the record, then the stored file. 404 for an unknown, malformed or foreign
    identifier alike."""
    await service.delete(scope, media_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
