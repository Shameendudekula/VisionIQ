"""The stale-job reaper (ADR-0013, decision 6b), run every 30 s by the maintenance process.

- ``running`` jobs whose heartbeat is older than :data:`STALE_AFTER_S` -> ``failed``
  (``worker_lost``); such ``cancelling`` jobs -> ``cancelled``;
- ``queued`` jobs no worker started within ``VISIONIQ_ANALYSIS_NOT_STARTED_AFTER_S`` -> ``failed``
  (``not_started``).

It **only changes recorded state**; it never stops or kills a process. Every write is a
compare-and-set judged by the database clock, so several reapers (several maintenance processes)
are harmless: whichever writes first wins and the others match nothing. A worker that later
returns finds its job no longer running and discards its results.
"""

import uuid
from dataclasses import dataclass, field
from typing import Final

from sqlalchemy.orm import Session, sessionmaker

from visioniq.core.logging import get_logger
from visioniq.modules.analysis import statements
from visioniq.modules.analysis.states import JobStatus

logger = get_logger(__name__)

STALE_AFTER_S: Final = 60  # four heartbeat intervals (owner decision B9 A)


@dataclass(frozen=True, slots=True)
class ReapReport:
    worker_lost: list[uuid.UUID] = field(default_factory=list)
    cancelled: list[uuid.UUID] = field(default_factory=list)
    not_started: list[uuid.UUID] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.worker_lost) + len(self.cancelled) + len(self.not_started)


def reap(
    sessions: sessionmaker[Session],
    *,
    not_started_after_s: int,
    stale_after_s: int = STALE_AFTER_S,
) -> ReapReport:
    with sessions.begin() as session:
        stale = session.execute(statements.reap_stale(stale_after_s)).all()
        never_started = session.execute(statements.reap_not_started(not_started_after_s)).all()
    report = ReapReport(
        worker_lost=[row.id for row in stale if row.status == JobStatus.FAILED.value],
        cancelled=[row.id for row in stale if row.status == JobStatus.CANCELLED.value],
        not_started=[row.id for row in never_started],
    )
    for job_id in report.worker_lost:
        logger.warning("job_reaped", job_id=str(job_id), error="worker_lost")
    for job_id in report.cancelled:
        logger.info("job_reaped", job_id=str(job_id), status="cancelled")
    for job_id in report.not_started:
        logger.warning("job_reaped", job_id=str(job_id), error="not_started")
    return report
