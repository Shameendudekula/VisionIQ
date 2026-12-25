"""Private video archive and image previews. No server codec dependency."""

import hashlib
import io
from dataclasses import asdict
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Request, Response
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from visioniq.core.errors import AppError, NotFoundError
from visioniq.core.security.cookies import no_store
from visioniq.modules.identity.dependencies import CurrentWorkspaceDep
from visioniq.modules.media.dependencies import MediaResourcesDep, MediaServiceDep
from visioniq.modules.media.errors import (
    FileNameInvalidError,
    MediaTypeMismatchError,
    UnsupportedMediaTypeError,
    UploadTooLargeError,
)
from visioniq.modules.media.filenames import FileNameError, file_name_from_header
from visioniq.modules.media.router import _declares_more_than
from visioniq.modules.media.schemas import MediaItem
from visioniq.modules.media.service import ArchiveFormat, PreparedClip
from visioniq.modules.media.videos import VideoInvalidError, inspect_video
from visioniq.storage.keys import StorageKey

router = APIRouter(prefix="/media", tags=["library"])


class InvalidContainerError(AppError):
    status_code = 422
    code = "video_invalid"
    message = "Invalid or unsupported video container."


def inspect_container(data: bytes, mime: str) -> PreparedClip:
    handle = io.BytesIO(data)
    try:
        info = inspect_video(handle, len(data), max_pixels=3840 * 2160, max_duration_s=60)
    except VideoInvalidError:
        raise InvalidContainerError from None
    if info.content_type != mime:
        raise MediaTypeMismatchError
    cleaned = handle.getvalue()
    return PreparedClip(
        cleaned,
        hashlib.sha256(cleaned).digest(),
        info.width,
        info.height,
        info.duration_ms / 1000,
        format=ArchiveFormat("mp4" if mime == "video/mp4" else "mov", mime),
        metadata=asdict(info),
    )


@router.post("/containers", status_code=201)
async def upload(
    request: Request,
    response: Response,
    scope: CurrentWorkspaceDep,
    media: MediaResourcesDep,
    service: MediaServiceDep,
) -> dict[str, Any]:
    no_store(response)
    mime = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if mime not in {"video/mp4", "video/quicktime"}:
        raise UnsupportedMediaTypeError
    if _declares_more_than(request.headers, media.max_video_bytes):
        raise UploadTooLargeError(media.max_video_bytes)
    try:
        name = file_name_from_header(request.headers.get("content-disposition"))
    except FileNameError:
        raise FileNameInvalidError from None
    result = await service.upload_container(scope, request.stream(), mime, name)
    asset = result.asset
    if result.created:
        response.headers["Location"] = f"/api/v1/media/{asset.id}"
    else:
        response.status_code = 200
    return dict(**MediaItem.of(asset).model_dump(), kind="video", video=asset.video_info)


@router.get("/{mid}/thumbnail")
async def thumbnail(
    mid: UUID, scope: CurrentWorkspaceDep, media: MediaResourcesDep, service: MediaServiceDep
) -> Response:
    asset = await service.get(scope, str(mid))
    if asset.duration is not None:
        raise NotFoundError

    def preview() -> bytes:
        with media.storage.open(StorageKey(asset.storage_key)) as f, Image.open(f) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
            image.thumbnail((320, 320))
            image.info.clear()
            out = io.BytesIO()
            image.save(out, "WEBP")
            return out.getvalue()

    return Response(
        await run_in_threadpool(preview),
        media_type="image/webp",
        headers={"Cache-Control": "private, no-store"},
    )
