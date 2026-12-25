"""FastAPI dependencies for media routes."""

from typing import Annotated, cast

from fastapi import Depends, Request

from visioniq.api.deps import DbSessionDep
from visioniq.modules.media.resources import MediaResources
from visioniq.modules.media.service import MediaService


def get_media_resources(request: Request) -> MediaResources:
    return cast(MediaResources, request.app.state.media)


MediaResourcesDep = Annotated[MediaResources, Depends(get_media_resources)]


def get_media_service(session: DbSessionDep, media: MediaResourcesDep) -> MediaService:
    return MediaService(session, media)


MediaServiceDep = Annotated[MediaService, Depends(get_media_service)]
