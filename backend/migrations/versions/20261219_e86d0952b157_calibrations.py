"""Number fitted profiles and threshold revisions. Never guess past manual edits."""

import sqlalchemy as sa
from alembic import op

revision = "e86d0952b157"
down_revision = "d253abb60f63"


def upgrade() -> None:
    op.create_table(
        "calibration_versions",
        sa.Column(
            "profile_id",
            sa.Uuid,
            sa.ForeignKey("anomaly_profiles.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("number", sa.Integer, primary_key=True),
        sa.Column(
            "fit_id", sa.Uuid, sa.ForeignKey("analysis_jobs.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("override", sa.Float),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.execute("""
 INSERT INTO calibration_versions(profile_id,number,fit_id,override,created_at)
 SELECT p.id,row_number() OVER (PARTITION BY p.id ORDER BY j.created_at,j.id),j.id,
 CASE WHEN p.latest_fit=j.id THEN p.threshold END,j.created_at
 FROM anomaly_profiles p JOIN analysis_jobs j
 ON p.id=j.profile_id AND p.workspace_id=j.workspace_id WHERE j.task='anomaly_fit'
 """)


def downgrade() -> None:
    if op.get_bind().scalar(sa.text("SELECT EXISTS(SELECT FROM calibration_versions)")):
        raise RuntimeError("Refusing to downgrade: calibration history exists")
    op.drop_table("calibration_versions")
