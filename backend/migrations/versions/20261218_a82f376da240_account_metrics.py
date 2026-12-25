"""Preferences, minimal security events and worker measurements."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "a82f376da240"
down_revision = "46fdab231cb7"


def upgrade() -> None:
    op.create_table(
        "audit_events",
        sa.Column("id", sa.BigInteger, sa.Identity(always=True), primary_key=True),
        sa.Column("user_id", sa.Uuid, sa.ForeignKey("users.id", ondelete="SET NULL"), index=True),
        sa.Column("event", sa.String(48), nullable=False),
        sa.Column("details", JSONB, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_table(
        "user_preferences",
        sa.Column(
            "user_id", sa.Uuid, sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("theme", sa.String(10), server_default="system", nullable=False),
        sa.Column("notify_job_finished", sa.Boolean, server_default="true", nullable=False),
        sa.Column("notify_job_failed", sa.Boolean, server_default="true", nullable=False),
        sa.Column("default_confidence", sa.Float, server_default="0.5", nullable=False),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("notifications_seen_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "run_measurements",
        sa.Column("id", sa.BigInteger, sa.Identity(always=True), primary_key=True),
        sa.Column(
            "workspace_id",
            sa.Uuid,
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            index=True,
            nullable=False,
        ),
        sa.Column(
            "job_id", sa.Uuid, sa.ForeignKey("analysis_jobs.id", ondelete="CASCADE"), unique=True
        ),
        *(
            sa.Column(k, sa.String(n), nullable=False)
            for k, n in (("source", 8), ("task", 32), ("model_key", 100), ("device", 16))
        ),
        sa.Column("frames", sa.Integer, nullable=False),
        *(
            sa.Column(k, sa.Float, nullable=False)
            for k in ("wall_ms", "preprocess_ms", "inference_ms", "postprocess_ms")
        ),
        *(
            sa.Column(k, sa.Float)
            for k in ("p95_ms", "load_ms", "cpu_ms", "peak_rss_mb", "accelerator_mb")
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )


def downgrade() -> None:
    if op.get_bind().scalar(
        sa.text(
            "SELECT EXISTS(SELECT FROM audit_events)"
            " OR EXISTS(SELECT FROM user_preferences) OR EXISTS(SELECT FROM run_measurements)"
        )
    ):
        raise RuntimeError("Refusing to downgrade: account or measurement rows exist")
    for table in ("run_measurements", "user_preferences", "audit_events"):
        op.drop_table(table)
