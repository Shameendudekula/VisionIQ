"""Relay committed work to Celery. Delivery can repeat. The database claim cannot."""

import sys
import time
from datetime import timedelta
from pathlib import Path

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, sessionmaker

from visioniq.core.config import get_worker_settings
from visioniq.core.logging import get_logger
from visioniq.db.session import create_sync_engine
from visioniq.modules.analysis.models import AnalysisJob as Job
from visioniq.modules.analysis.queue import CeleryJobQueue, JobQueue


def dispatch(sessions: sessionmaker[Session], queue: JobQueue) -> int:
    with sessions.begin() as session:
        job = session.scalar(
            select(Job)
            .where(
                Job.status == "queued",
                or_(
                    Job.dispatched_at.is_(None),
                    Job.dispatched_at < func.now() - timedelta(seconds=60),
                ),
            )
            .order_by(Job.dispatched_at.asc().nulls_first(), Job.created_at)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        if job is None:
            return 0
        if job.task in {"video", "tracking", "comparison", "benchmark", "anomaly_fit"}:
            queue.send_long(job.id)
        else:
            queue.send(job.id)
        job.dispatched_at = func.now()
        return 1


def main() -> None:
    beat = Path("/tmp/relay.heartbeat")
    if "--check" in sys.argv:
        sys.exit(0 if beat.exists() and time.time() - beat.stat().st_mtime < 30 else 1)
    cfg = get_worker_settings()
    sessions = sessionmaker(create_sync_engine(cfg, application_name="visioniq-relay"))
    queue = CeleryJobQueue(cfg)
    while True:
        try:
            sent = dispatch(sessions, queue)
            beat.touch()
            if not sent:
                time.sleep(0.35)
        except Exception as exc:
            get_logger(__name__).warning("dispatch_retry", error_type=type(exc).__name__)
            time.sleep(2)


if __name__ == "__main__":
    main()
