"""Versioned method catalogue and measurement samples."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "46fdab231cb7"
down_revision = "7cb4c78b13fa"


def upgrade() -> None:
    models = op.create_table(
        "ml_models",
        sa.Column("key", sa.String(64), primary_key=True),
        sa.Column("task", sa.String(16), nullable=False),
        sa.Column("sha256", sa.String(64)),
    )
    op.bulk_insert(
        models,
        [
            {
                "key": "fasterrcnn-resnet50-fpn-v2",
                "task": "detection",
                "sha256": "dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf",
            },
            {
                "key": "resnet50",
                "task": "classification",
                "sha256": "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",
            },
            {
                "key": "resnet50-flip",
                "task": "classification",
                "sha256": "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",
            },
            {"key": "rgb-kmeans-4", "task": "segmentation", "sha256": None},
            {"key": "rgb-kmeans-6", "task": "segmentation", "sha256": None},
            {"key": "local-contrast", "task": "anomaly", "sha256": None},
            {"key": "global-contrast", "task": "anomaly", "sha256": None},
        ],
    )
    op.create_table(
        "performance_measurements",
        sa.Column(
            "job_id",
            sa.UUID(),
            sa.ForeignKey("analysis_jobs.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "model_key",
            sa.String(64),
            sa.ForeignKey("ml_models.key", ondelete="RESTRICT"),
            primary_key=True,
        ),
        sa.Column("iteration", sa.Integer(), primary_key=True),
        sa.Column("samples", JSONB(), nullable=False),
    )


def downgrade() -> None:
    if op.get_bind().scalar(sa.text("SELECT EXISTS(SELECT FROM performance_measurements)")):
        raise RuntimeError("Measurements present. Restore from a separate pre-upgrade backup.")
    op.drop_table("performance_measurements")
    op.drop_table("ml_models")
