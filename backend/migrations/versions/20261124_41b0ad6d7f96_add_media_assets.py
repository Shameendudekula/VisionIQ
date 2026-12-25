"""add media assets

Adds ``media_assets`` (Phase 3, batch B8; ADR-0012).

Written by hand from the ORM model and checked with ``alembic check``:
- the CHECK constraints mirror ``visioniq.modules.media.models`` (the storage key must be the key
  the server builds from the row's own workspace, ID and format);
- downgrade refuses to run while ``media_assets`` has rows unless ``-x allow_data_loss=true`` is
  given (the policy of the earlier revisions): dropping the table would leave every stored image
  without a record, so the clean-up task would delete them all.

Revision ID: 41b0ad6d7f96
Revises: 073ba82d3828
Create Date: 2026-11-24 15:30:00.000000+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import context, op

revision: str = "41b0ad6d7f96"
down_revision: str | Sequence[str] | None = "073ba82d3828"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "media_assets",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("storage_key", sa.String(length=128), nullable=False),
        sa.Column("content_type", sa.String(length=32), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256", sa.LargeBinary(length=32), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("orientation", sa.SmallInteger(), nullable=True),
        sa.Column("display_name", sa.String(length=255), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "content_type IN ('image/jpeg', 'image/png', 'image/webp')",
            name=op.f("ck_media_assets_content_type_allowed"),
        ),
        sa.CheckConstraint(
            "storage_key = 'workspaces/' || workspace_id::text || '/media/' || id::text || "
            "'/original.' || CASE content_type WHEN 'image/jpeg' THEN 'jpg' "
            "WHEN 'image/png' THEN 'png' WHEN 'image/webp' THEN 'webp' END",
            name=op.f("ck_media_assets_storage_key_matches_row"),
        ),
        sa.CheckConstraint("size_bytes > 0", name=op.f("ck_media_assets_size_positive")),
        sa.CheckConstraint(
            "width > 0 AND height > 0", name=op.f("ck_media_assets_dimensions_positive")
        ),
        sa.CheckConstraint(
            "orientation BETWEEN 1 AND 8", name=op.f("ck_media_assets_orientation_valid")
        ),
        sa.CheckConstraint("octet_length(sha256) = 32", name=op.f("ck_media_assets_sha256_length")),
        sa.CheckConstraint(
            "display_name ~ '[^[:space:]]'", name=op.f("ck_media_assets_display_name_not_blank")
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name=op.f("fk_media_assets_workspace_id_workspaces"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_media_assets")),
        sa.UniqueConstraint("storage_key", name=op.f("uq_media_assets_storage_key")),
        sa.UniqueConstraint(
            "workspace_id", "sha256", name=op.f("uq_media_assets_workspace_id_sha256")
        ),
    )
    op.create_index(
        "ix_media_assets_workspace_id_created_at_id",
        "media_assets",
        ["workspace_id", "created_at", "id"],
        unique=False,
    )


def downgrade() -> None:
    _refuse_if_media_exists()
    op.drop_index("ix_media_assets_workspace_id_created_at_id", table_name="media_assets")
    op.drop_table("media_assets")


def _refuse_if_media_exists() -> None:
    """Skipped in offline ``--sql`` mode, where there is no database to ask."""
    if context.is_offline_mode():
        return
    allow_data_loss = context.get_x_argument(as_dictionary=True).get("allow_data_loss") == "true"
    has_media = (
        op.get_bind().execute(sa.text("SELECT EXISTS (SELECT 1 FROM media_assets)")).scalar()
    )
    if has_media and not allow_data_loss:
        raise RuntimeError(
            "Refusing to downgrade: media_assets has rows, and their stored images would be left "
            "without a record. Back up the database and the media volume, then re-run with "
            "`-x allow_data_loss=true` if losing them is intended."
        )
