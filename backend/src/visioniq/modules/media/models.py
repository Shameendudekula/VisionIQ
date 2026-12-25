"""``media_assets``: one row per stored image (Phase 3, ADR-0012; docs/database-design.md).

- Every value is extracted by the server, never taken from the client: the format from the
  signature, the dimensions and orientation from the parsed file, the size and SHA-256 of the
  cleaned file that is actually stored. ``display_name`` is the sanitised upload name, for display
  only.
- ``storage_key`` is unique and, by a CHECK constraint, exactly the key the server builds from
  this row's own workspace, ID and format: a row can never point at another workspace's object.
- ``width``/``height`` are as displayed (orientation applied); ``orientation`` is the EXIF value
  1-8 kept in the stored file, or NULL when there was none or it could not be read (the image is
  then shown as stored).
- ``(workspace_id, sha256)`` is unique: uploading identical content again returns the existing
  item instead of storing a copy.
- ``workspace_id`` RESTRICTs like ``workspaces.owner_id``: deleting a workspace must go through
  the service layer, which also deletes the stored objects (ADR-0012, point 5).
- Rows are deleted outright (no soft delete), before their objects.
"""

import uuid

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    ForeignKey,
    Index,
    LargeBinary,
    SmallInteger,
    String,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from visioniq.db.base import Base
from visioniq.db.columns import CreatedAt, UUIDPrimaryKey

DISPLAY_NAME_MAX_LENGTH = 255
STORAGE_KEY_MAX_LENGTH = 128
CONTENT_TYPE_MAX_LENGTH = 32
SHA256_BYTES = 32
_HAS_NON_SPACE = "[^[:space:]]"

_STORAGE_KEY_MATCHES_ROW = (
    "storage_key = 'workspaces/' || workspace_id::text || '/media/' || id::text || '/original.' || "
    "CASE content_type WHEN 'image/jpeg' THEN 'jpg' WHEN 'image/png' THEN 'png' "
    "WHEN 'image/webp' THEN 'webp' WHEN 'application/zip' THEN 'zip' "
    "WHEN 'video/mp4' THEN 'mp4' WHEN 'video/quicktime' THEN 'mov' END"
)


class MediaAsset(Base):
    __tablename__ = "media_assets"
    __table_args__ = (
        CheckConstraint(
            "content_type IN ('image/jpeg', 'image/png', 'image/webp', 'application/zip', "
            "'video/mp4', 'video/quicktime')",
            name="content_type_allowed",
        ),
        CheckConstraint(_STORAGE_KEY_MATCHES_ROW, name="storage_key_matches_row"),
        CheckConstraint("size_bytes > 0", name="size_positive"),
        CheckConstraint("width > 0 AND height > 0", name="dimensions_positive"),
        CheckConstraint("orientation BETWEEN 1 AND 8", name="orientation_valid"),
        CheckConstraint(f"octet_length(sha256) = {SHA256_BYTES}", name="sha256_length"),
        CheckConstraint(f"display_name ~ '{_HAS_NON_SPACE}'", name="display_name_not_blank"),
        UniqueConstraint("workspace_id", "sha256"),
        # Newest-first listing per workspace (keyset pagination on created_at, id).
        Index(
            "ix_media_assets_workspace_id_created_at_id",
            "workspace_id",
            "created_at",
            "id",
        ),
    )

    id: Mapped[UUIDPrimaryKey]
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="RESTRICT")
    )
    storage_key: Mapped[str] = mapped_column(String(STORAGE_KEY_MAX_LENGTH), unique=True)
    content_type: Mapped[str] = mapped_column(String(CONTENT_TYPE_MAX_LENGTH))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[bytes] = mapped_column(LargeBinary(SHA256_BYTES))
    width: Mapped[int]
    height: Mapped[int]
    duration: Mapped[float | None]
    video_info: Mapped[dict[str, object] | None] = mapped_column(JSONB)
    orientation: Mapped[int | None] = mapped_column(SmallInteger)
    display_name: Mapped[str] = mapped_column(String(DISPLAY_NAME_MAX_LENGTH))
    created_at: Mapped[CreatedAt]
