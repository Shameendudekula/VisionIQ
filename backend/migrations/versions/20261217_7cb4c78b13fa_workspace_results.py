"""Extend the historical workflow without re-keying any rows."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "7cb4c78b13fa"
down_revision = "15ac1e3270ef"


def constraints(extended: bool) -> None:
    image_types = "'image/jpeg','image/png','image/webp'"
    cases = "WHEN 'image/jpeg' THEN 'jpg' WHEN 'image/png' THEN 'png' WHEN 'image/webp' THEN 'webp'"
    tasks = "'detection'"
    if extended:
        image_types += ",'application/zip'"
        cases += " WHEN 'application/zip' THEN 'zip'"
        tasks += (
            ",'classification','segmentation','anomaly','video','tracking','comparison','benchmark'"
        )
    for table, name, expr in [
        ("media_assets", "content_type_allowed", f"content_type IN ({image_types})"),
        (
            "media_assets",
            "storage_key_matches_row",
            "storage_key = 'workspaces/' || workspace_id::text || '/media/' || "
            "id::text || '/original.' || "
            f"CASE content_type {cases} END",
        ),
        ("analysis_jobs", "task_allowed", f"task IN ({tasks})"),
    ]:
        key = op.f(f"ck_{table}_{name}")
        op.drop_constraint(key, table, type_="check")
        op.create_check_constraint(key, table, expr)


def upgrade() -> None:
    op.add_column("users", sa.Column("theme", sa.String(5), nullable=False, server_default="dark"))
    op.add_column(
        "pending_registrations",
        sa.Column("reset_user_id", sa.UUID(), sa.ForeignKey("users.id", ondelete="RESTRICT")),
    )
    op.add_column("media_assets", sa.Column("duration", sa.Float()))
    for col in [
        sa.Column("result", JSONB()),
        sa.Column("artifact", sa.LargeBinary()),
        sa.Column("artifact_type", sa.String(16)),
        sa.Column("dispatched_at", sa.DateTime(timezone=True)),
        sa.Column("progress", sa.Integer(), nullable=False, server_default="0"),
    ]:
        op.add_column("analysis_jobs", col)
    op.execute("UPDATE analysis_jobs SET progress=100 WHERE status='succeeded'")
    constraints(True)


def downgrade() -> None:
    if op.get_bind().scalar(
        sa.text(
            "SELECT EXISTS(SELECT FROM analysis_jobs WHERE result IS NOT NULL OR "
            "dispatched_at IS NOT NULL OR task <> 'detection') OR EXISTS(SELECT FROM "
            "pending_registrations WHERE reset_user_id IS NOT NULL) OR EXISTS(SELECT "
            "FROM media_assets WHERE duration IS NOT NULL) OR EXISTS(SELECT FROM "
            "users WHERE theme <> 'dark')"
        )
    ):
        raise RuntimeError(
            "Recovery data present. Restore the pre-upgrade backup into a separate instance."
        )
    constraints(False)
    for name in ["result", "artifact", "artifact_type", "dispatched_at", "progress"]:
        op.drop_column("analysis_jobs", name)
    op.drop_column("media_assets", "duration")
    op.drop_column("pending_registrations", "reset_user_id")
    op.drop_column("users", "theme")
