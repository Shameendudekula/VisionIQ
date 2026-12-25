"""Workspace contrast profiles fitted by the existing queue."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "d253abb60f63"
down_revision = "c7715a220db3"


def tasks(add: bool) -> None:
    keys = (
        "'detection','classification','segmentation','anomaly',"
        "'video','tracking','comparison','benchmark'"
    )
    if add:
        keys += ",'anomaly_fit'"
    name = op.f("ck_analysis_jobs_task_allowed")
    op.drop_constraint(name, "analysis_jobs", type_="check")
    op.create_check_constraint(name, "analysis_jobs", f"task IN ({keys})")


def upgrade() -> None:
    op.create_table(
        "anomaly_profiles",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column(
            "workspace_id",
            sa.Uuid,
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(80), nullable=False),
        sa.Column("model_key", sa.String(64), nullable=False),
        sa.Column("media_ids", JSONB, nullable=False),
        sa.Column("latest_fit", sa.Uuid, nullable=False),
        sa.Column("threshold", sa.Float),
        sa.UniqueConstraint("workspace_id", "name"),
    )
    op.add_column(
        "analysis_jobs",
        sa.Column("profile_id", sa.Uuid, sa.ForeignKey("anomaly_profiles.id", ondelete="CASCADE")),
    )
    op.create_index("ix_analysis_jobs_profile_id", "analysis_jobs", ["profile_id"])
    tasks(True)


def downgrade() -> None:
    if op.get_bind().scalar(sa.text("SELECT EXISTS(SELECT FROM anomaly_profiles)")):
        raise RuntimeError("Refusing to downgrade: anomaly profiles exist")
    tasks(False)
    op.drop_column("analysis_jobs", "profile_id")
    op.drop_table("anomaly_profiles")
