"""Wake the job relay and the notifier with PostgreSQL notifications instead of fast polling.

Additive and data-free: two trigger functions and two triggers. ``pg_notify`` is transactional,
so a notification is delivered only when the inserting/updating transaction commits; a rolled-back
job or email never wakes anyone, and a committed one always does (or is found by the periodic
safety sweep if no listener was connected at that moment). The rows stay the outbox: nothing is
published before commit, and the relay and notifier keep their existing claim logic.
"""

from alembic import op

revision = "f3a1c9d2b7e4"
down_revision = "e86d0952b157"

# A frozen copy of visioniq.db.notify's DDL (the models attach the same statements; a test keeps
# them identical).
JOB_FUNCTION_SQL = """
CREATE OR REPLACE FUNCTION visioniq_notify_job_queued() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  PERFORM pg_notify('visioniq_jobs', '');
  RETURN NULL;
END $$
"""
JOB_TRIGGER_SQL = """
CREATE TRIGGER analysis_jobs_notify_queued
AFTER INSERT OR UPDATE OF status, dispatched_at ON analysis_jobs
FOR EACH ROW WHEN (NEW.status = 'queued' AND NEW.dispatched_at IS NULL)
EXECUTE FUNCTION visioniq_notify_job_queued()
"""
OUTBOX_FUNCTION_SQL = """
CREATE OR REPLACE FUNCTION visioniq_notify_outbox() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  PERFORM pg_notify('visioniq_outbox', '');
  RETURN NULL;
END $$
"""
OUTBOX_TRIGGER_SQL = """
CREATE TRIGGER email_outbox_notify_insert
AFTER INSERT ON email_outbox
FOR EACH ROW EXECUTE FUNCTION visioniq_notify_outbox()
"""


def upgrade() -> None:
    for statement in (JOB_FUNCTION_SQL, JOB_TRIGGER_SQL, OUTBOX_FUNCTION_SQL, OUTBOX_TRIGGER_SQL):
        op.execute(statement)


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS email_outbox_notify_insert ON email_outbox")
    op.execute("DROP FUNCTION IF EXISTS visioniq_notify_outbox()")
    op.execute("DROP TRIGGER IF EXISTS analysis_jobs_notify_queued ON analysis_jobs")
    op.execute("DROP FUNCTION IF EXISTS visioniq_notify_job_queued()")
