"""Keep job retry lineage, with no change to stored parameters."""

import sqlalchemy as sa
from alembic import op

revision = "bdd76143a2af"
down_revision = "a82f376da240"


def upgrade() -> None:
    op.add_column(
        "analysis_jobs",
        sa.Column("retry_of_id", sa.Uuid, sa.ForeignKey("analysis_jobs.id", ondelete="SET NULL")),
    )


def downgrade() -> None:
    if op.get_bind().scalar(
        sa.text("SELECT EXISTS(SELECT FROM analysis_jobs WHERE retry_of_id IS NOT NULL)")
    ):
        raise RuntimeError("Refusing to downgrade: retry history exists")
    op.drop_column("analysis_jobs", "retry_of_id")
