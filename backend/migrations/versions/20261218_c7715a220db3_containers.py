"""Extend media storage for privately streamed MP4 and MOV containers."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "c7715a220db3"
down_revision = "bdd76143a2af"


def constraints(extended: bool) -> None:
    kinds = "'image/jpeg','image/png','image/webp','application/zip'"
    cases = (
        "WHEN 'image/jpeg' THEN 'jpg' WHEN 'image/png' THEN 'png' "
        "WHEN 'image/webp' THEN 'webp' WHEN 'application/zip' THEN 'zip'"
    )
    if extended:
        kinds += ",'video/mp4','video/quicktime'"
        cases += " WHEN 'video/mp4' THEN 'mp4' WHEN 'video/quicktime' THEN 'mov'"
    for name, expr in [
        ("content_type_allowed", f"content_type IN ({kinds})"),
        (
            "storage_key_matches_row",
            "storage_key = 'workspaces/' || workspace_id::text || '/media/' || "
            "id::text || '/original.' || "
            f"CASE content_type {cases} END",
        ),
    ]:
        key = op.f(f"ck_media_assets_{name}")
        op.drop_constraint(key, "media_assets", type_="check")
        op.create_check_constraint(key, "media_assets", expr)


def upgrade() -> None:
    op.add_column("media_assets", sa.Column("video_info", JSONB))
    constraints(True)


def downgrade() -> None:
    if op.get_bind().scalar(
        sa.text("SELECT EXISTS(SELECT FROM media_assets WHERE content_type LIKE 'video/%')")
    ):
        raise RuntimeError("Refusing to downgrade: stored video containers exist")
    constraints(False)
    op.drop_column("media_assets", "video_info")
