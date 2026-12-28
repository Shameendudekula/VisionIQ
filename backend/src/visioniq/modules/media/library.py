import hashlib
import io
import math
import zipfile
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Form, HTTPException, Request, Response, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict
from redis.exceptions import RedisError
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool

from visioniq.api.deps import DbSessionDep, ResourcesDep, SettingsDep
from visioniq.core.errors import ServiceUnavailableError
from visioniq.core.security.cookies import no_store
from visioniq.core.security.direct_upload import issue_ticket
from visioniq.modules.identity.dependencies import CurrentUserDep, CurrentWorkspaceDep
from visioniq.modules.media.dependencies import MediaResourcesDep, MediaServiceDep
from visioniq.modules.media.images import parse_declared_type
from visioniq.modules.media.models import MediaAsset as Asset
from visioniq.modules.media.service import PreparedClip, UploadRequest
from visioniq.storage.keys import StorageKey

router = APIRouter(prefix="/media", tags=["library"])


def info(asset: Asset) -> dict[str, Any]:
    return dict(
        id=asset.id,
        filename=asset.display_name,
        width=asset.width,
        height=asset.height,
        duration=asset.duration,
        size_bytes=asset.size_bytes,
        created_at=asset.created_at,
    )


@router.post("/images", status_code=201)
async def upload(
    scope: CurrentWorkspaceDep, service: MediaServiceDep, file: UploadFile
) -> dict[str, Any]:
    typ = parse_declared_type(file.content_type)
    if not typ:
        raise HTTPException(415, "Unsupported image format")

    async def stream() -> Any:
        while chunk := await file.read(65536):
            yield chunk

    return info((await service.upload(scope, UploadRequest(typ, file.filename), stream())).asset)


class UploadTicketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    endpoint: Literal["/media/images", "/media/videos", "/media/containers"]


@router.post("/upload-ticket", status_code=201)
async def upload_ticket(
    data: UploadTicketRequest,
    response: Response,
    current: CurrentUserDep,
    settings: SettingsDep,
    resources: ResourcesDep,
) -> dict[str, Any]:
    """A single-use ticket for one upload straight to the API's own address (cloud deployments;
    ``visioniq.core.security.direct_upload``). 404 unless direct uploads are enabled."""
    no_store(response)
    if not settings.direct_upload_enabled:
        raise HTTPException(404)
    ttl = settings.direct_upload_ticket_ttl_s
    try:
        ticket = await issue_ticket(
            resources.redis,
            endpoint=data.endpoint,
            session_hash=current.session_token_hash,
            ttl_s=ttl,
        )
    except (RedisError, OSError, TimeoutError):
        raise ServiceUnavailableError from None
    return {"ticket": ticket, "path": "/direct" + data.endpoint, "expires_in": ttl}


def jpeg(file: UploadFile, pixels: int) -> Image.Image:
    if file.content_type != "image/jpeg" or not file.size or file.size > 1024 * 1024:
        raise HTTPException(422, "Invalid JPEG sample")
    try:
        with Image.open(file.file, formats=["JPEG"]) as image:
            if image.width * image.height > pixels or max(image.size) > 1280:
                raise HTTPException(413, "Frame too large")
            # Pillow copies JPEG comments into the converted image and saves them
            # again by default. Keep only the decoded pixels for live and video.
            pixels_only = image.convert("RGB")
            pixels_only.info.clear()
            return pixels_only
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        raise HTTPException(422, "Invalid frame") from None


def pack(frames: list[UploadFile], times: list[float], duration: float) -> PreparedClip:
    if (
        not 1 <= len(frames) <= 60
        or len(times) != len(frames)
        or not math.isfinite(duration)
        or not 0 < duration <= 60
    ):
        raise HTTPException(422, "Invalid frame count or duration")
    data = io.BytesIO()
    size = None
    with zipfile.ZipFile(data, "w") as archive:
        # The final frame's display time is part of the content identity.
        # Keep sha256 equal to the exact bytes persisted by the media service.
        archive.comment = f"duration={float(duration).hex()}".encode("ascii")
        for i, (frame, t) in enumerate(zip(frames, times, strict=True)):
            if not 0 <= t < duration or (i and t <= times[i - 1]):
                raise HTTPException(422, "Invalid sample times")
            image = jpeg(frame, 960 * 720)
            if size and image.size != size:
                raise HTTPException(422, "Inconsistent size")
            size = image.size
            with archive.open(zipfile.ZipInfo(str(t)), "w") as dest:
                image.save(dest, "JPEG", quality=94)
    blob = data.getvalue()
    if not size or len(blob) > 64 * 1024**2:
        raise HTTPException(413, "Clip too large")
    return PreparedClip(blob, hashlib.sha256(blob).digest(), *size, duration)


@router.post("/videos", status_code=201)
async def upload_clip(
    scope: CurrentWorkspaceDep,
    service: MediaServiceDep,
    frames: list[UploadFile],
    times: Annotated[list[float], Form()],
    filename: Annotated[str, Form(max_length=255)],
    duration: Annotated[float, Form(gt=0, le=60)],
) -> dict[str, Any]:
    clip = await run_in_threadpool(pack, frames, times, duration)
    return info((await service.upload_clip(scope, clip, filename)).asset)


@router.get("/images")
async def library(
    scope: CurrentWorkspaceDep, db: DbSessionDep, video: bool = False, offset: int = 0
) -> list[dict[str, Any]]:
    rows = await db.scalars(
        select(Asset)
        .where(
            Asset.workspace_id == scope.workspace_id,
            ~Asset.content_type.in_(["video/mp4", "video/quicktime"]),
            Asset.duration.is_not(None) if video else Asset.duration.is_(None),
        )
        .order_by(Asset.created_at.desc(), Asset.id.desc())
        .offset(max(0, offset))
        .limit(25)
    )
    return [info(row) for row in rows]


@router.get("/{mid}/source")
@router.get("/{mid}/content")
async def source(
    mid: UUID,
    scope: CurrentWorkspaceDep,
    media: MediaResourcesDep,
    service: MediaServiceDep,
    request: Request,
    download: bool = False,
) -> Response:
    from visioniq.core.downloads import StoredFile, file_response

    asset = await service.get(scope, str(mid))
    key = StorageKey(asset.storage_key)
    suffix = {
        "image/jpeg": "jpg",
        "image/png": "png",
        "image/webp": "webp",
        "application/zip": "zip",
        "video/mp4": "mp4",
        "video/quicktime": "mov",
    }.get(asset.content_type, "bin")
    stored = StoredFile(
        lambda: media.storage.open(key), asset.size_bytes, asset.content_type, f"{mid}.{suffix}"
    )
    return file_response(
        stored, request.headers.get("Range"), disposition="attachment" if download else "inline"
    )


@router.get("/{mid}/frames/{index}")
async def frame(
    mid: UUID,
    index: int,
    scope: CurrentWorkspaceDep,
    media: MediaResourcesDep,
    service: MediaServiceDep,
) -> Response:
    asset = await service.get(scope, str(mid))
    if not asset.duration or asset.content_type != "application/zip":
        raise HTTPException(404)

    def read() -> bytes:
        with media.storage.open(StorageKey(asset.storage_key)) as f, zipfile.ZipFile(f) as z:
            if not 0 <= index < len(z.namelist()):
                raise HTTPException(404)
            return z.read(z.namelist()[index])

    return Response(
        await run_in_threadpool(read),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, no-store"},
    )


@router.delete("/images/{mid}", status_code=204)
async def remove(mid: UUID, scope: CurrentWorkspaceDep, service: MediaServiceDep) -> Response:
    await service.delete(scope, str(mid))
    return Response(status_code=204)
