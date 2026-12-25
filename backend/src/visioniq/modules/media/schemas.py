"""Response bodies for ``/api/v1/media`` (docs/api-design.md). The storage key is internal and
never part of a response."""

import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from visioniq.modules.media.models import MediaAsset


class MediaItem(BaseModel):
    id: uuid.UUID
    display_name: str = Field(description="The sanitised upload name; for display only.")
    content_type: str = Field(description="Detected from the file's content.")
    size_bytes: int = Field(description="Size of the stored file, after metadata removal.")
    width: int = Field(description="As displayed: the EXIF orientation is applied.")
    height: int
    orientation: int | None = Field(
        description="EXIF orientation 1-8 kept in the stored file; null when absent or unreadable."
    )
    sha256: str = Field(description="Hex SHA-256 of the stored file.")
    created_at: datetime

    @classmethod
    def of(cls, asset: MediaAsset) -> "MediaItem":
        return cls(
            id=asset.id,
            display_name=asset.display_name,
            content_type=asset.content_type,
            size_bytes=asset.size_bytes,
            width=asset.width,
            height=asset.height,
            orientation=asset.orientation,
            sha256=asset.sha256.hex(),
            created_at=asset.created_at,
        )


class MediaPage(BaseModel):
    items: list[MediaItem]
    next_cursor: str | None
