"""Relay committed work to Celery. Delivery can repeat. The database claim cannot."""

import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Final

from redis import Redis
from redis.exceptions import RedisError
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, sessionmaker

from visioniq.core.config import WorkerSettings, get_worker_settings
from visioniq.core.limits import runtime_budget_left_sync
from visioniq.core.logging import configure_logging, get_logger
from visioniq.db.notify import JOB_CHANNEL, Listener, listen_engine
from visioniq.db.session import create_sync_engine
from visioniq.modules.analysis.models import AnalysisJob as Job
from visioniq.modules.analysis.queue import CeleryJobQueue, JobQueue
from visioniq.worker.wake import request_wake

BEAT: Final = Path("/tmp/relay.heartbeat")
HEARTBEAT_S: Final = 10.0
logger = get_logger(__name__)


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


def drain(sessions: sessionmaker[Session], queue: JobQueue, *, limit: int = 1000) -> int:
    """Dispatch every job that is due now (bounded). Returns how many were sent."""
    sent = 0
    while sent < limit and dispatch(sessions, queue):
        sent += 1
    return sent


class Relay:
    """The relay loop: a NOTIFY wake-up (or the sweep interval) triggers a drain.

    The job table stays the outbox. Notifications come from a trigger and are transactional, so
    they arrive only after a job's insert commits; the sweep (at most ``relay_sweep_s``, never
    over 60 s) re-sends jobs whose message may have been lost and covers missed notifications.
    """

    def __init__(
        self,
        sessions: sessionmaker[Session],
        queue: JobQueue,
        *,
        sweep_s: float,
        listener: Listener | None = None,
        on_sent: Callable[[int], None] = lambda _n: None,
        beat: Path = BEAT,
        stopped: Callable[[], bool] = lambda: False,
    ) -> None:
        self.sessions, self.queue, self.sweep_s = sessions, queue, sweep_s
        self.listener, self.on_sent, self.beat, self.stopped = listener, on_sent, beat, stopped

    def step(self) -> int:
        """One drain, then wait for a wake-up or the sweep interval. Returns jobs sent."""
        try:
            sent = drain(self.sessions, self.queue)
            self.beat.touch()
            if sent:
                self.on_sent(sent)
        except Exception as exc:
            logger.warning("dispatch_retry", error_type=type(exc).__name__)
            time.sleep(2)
            return 0
        if self.listener is None:
            time.sleep(self.sweep_s)
        else:
            # Wake at least every HEARTBEAT_S so the health check's heartbeat stays fresh.
            waited = 0.0
            while not self.stopped() and waited < self.sweep_s:
                slice_s = min(HEARTBEAT_S, self.sweep_s - waited)
                if self.listener.wait(slice_s):
                    break
                waited += slice_s
                self.beat.touch()
        return sent

    def run(self) -> None:
        while not self.stopped():
            self.step()


def waker(cfg: WorkerSettings) -> Callable[[int], None]:
    """After a dispatch, ask for an on-demand ML runtime (no-op unless ``ml_on_demand``; never
    while inference is paused, so jobs queued before the pause wait instead of starting it)."""
    if not cfg.ml_on_demand or cfg.inference_paused:
        return lambda _n: None
    redis = Redis.from_url(str(cfg.redis_url), socket_timeout=5, socket_connect_timeout=2)

    def wake(_n: int) -> None:
        try:
            if not runtime_budget_left_sync(redis, cfg):
                return  # the month's runtime time is used: queued jobs wait (new ones are refused)
            request_wake(redis, cfg.ml_wake_key, cfg.ml_idle_s)
        except RedisError as exc:  # the next sweep re-sends the job and retries the wake-up
            logger.warning("ml_wake_failed", error_type=type(exc).__name__)

    return wake


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--check" in args:
        return 0 if BEAT.exists() and time.time() - BEAT.stat().st_mtime < 30 else 1
    cfg = get_worker_settings()
    configure_logging(cfg)
    sessions = sessionmaker(create_sync_engine(cfg, application_name="visioniq-relay"))
    queue = CeleryJobQueue(cfg)
    on_sent = waker(cfg)
    if "--once" in args:
        # Scheduled drain (scale-to-zero): send what is due, then exit.
        sent = drain(sessions, queue)
        if sent:
            on_sent(sent)
        logger.info("dispatch_drained", sent=sent)
        return 0
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    listener = Listener(
        listen_engine(cfg, application_name="visioniq-relay-listen"),
        JOB_CHANNEL,
        stopped=stop.is_set,
    )
    relay = Relay(
        sessions,
        queue,
        sweep_s=cfg.relay_sweep_s,
        listener=listener,
        on_sent=on_sent,
        stopped=stop.is_set,
    )
    try:
        relay.run()
    finally:
        listener.close()
        queue.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
