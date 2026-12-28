"""The maintenance process (batch B9; owner decision C): ``python -m visioniq.worker.maintenance``.

- **Reaper** every :data:`REAP_INTERVAL_S` (ADR-0013, decision 6b;
  :mod:`visioniq.modules.analysis.reaper`).
- **Media clean-up** every :data:`CLEANUP_INTERVAL_S` (ADR-0012, point 5;
  :mod:`visioniq.modules.media.cleanup`): orphaned originals older than an hour and stale
  temporary files. It needs the media volume.

**Several instances are safe.** The reaper's writes are compare-and-set, so a second reaper
matches nothing. The clean-up runs only while holding a PostgreSQL advisory lock
(``pg_try_advisory_lock``), so at most one instance deletes at a time; the others skip that round.
Each deletion is idempotent anyway.

**Health:** a heartbeat file (``VISIONIQ_MAINTENANCE_HEARTBEAT_FILE``, owner-only, written
atomically) records every reaper pass. ``--check`` (a separate process, used by health checks)
reads it and exits 0 (healthy), 1 (unhealthy: missing, stale, stopped) or 2 (degraded: the last
passes failed). SIGTERM or SIGINT stops the process after the current pass.

``--once`` runs one reaper pass and one clean-up pass, then exits (1 if either failed): for a
scheduler that starts the process (the cloud deployment's periodic job) instead of a resident
process.

It uses the worker's settings and no ML package.
"""

import argparse
import asyncio
import json
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from types import FrameType
from typing import Final

from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

from visioniq.core.config import ConfigurationError, Settings, get_worker_settings
from visioniq.core.logging import configure_logging, get_logger
from visioniq.db.session import create_engine, create_session_factory, create_sync_engine
from visioniq.modules.analysis.reaper import reap
from visioniq.modules.media.cleanup import CleanupReport, remove_orphaned_media
from visioniq.modules.notifications.health import HeartbeatWriter, NotifierState, read_heartbeat
from visioniq.storage.base import StorageBackend, StorageError
from visioniq.storage.local import LocalStorage

logger = get_logger(__name__)

REAP_INTERVAL_S: Final = 30.0  # owner decision C
CLEANUP_INTERVAL_S: Final = 60 * 60.0  # owner decision C
STALE_HEARTBEAT_S: Final = 3 * REAP_INTERVAL_S  # --check: older than three passes is unhealthy
CLEANUP_LOCK_KEY: Final = 0x5649514D45444941  # "VIQMEDIA": one clean-up at a time, cluster-wide


def cleanup_with_lock(
    engine: Engine,
    run_cleanup: Callable[[], CleanupReport],
) -> CleanupReport | None:
    """Run ``run_cleanup`` only if this process can take the clean-up advisory lock; ``None``
    when another instance holds it. The lock lives on one dedicated connection for the run."""
    with engine.connect() as connection:
        if not connection.scalar(
            text("SELECT pg_try_advisory_lock(:key)"), {"key": CLEANUP_LOCK_KEY}
        ):
            connection.rollback()
            logger.info("media_cleanup_skipped", reason="another_instance_running")
            return None
        try:
            return run_cleanup()
        finally:
            connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": CLEANUP_LOCK_KEY})
            connection.commit()


def _media_cleanup(settings: Settings, storage: StorageBackend) -> CleanupReport:
    """B8's clean-up is asynchronous; it gets its own short-lived event loop and engine."""

    async def run() -> CleanupReport:
        engine = create_engine(settings, application_name="visioniq-maintenance")
        try:
            return await remove_orphaned_media(create_session_factory(engine), storage)
        finally:
            await engine.dispose()

    return asyncio.run(run())


class Maintenance:
    def __init__(
        self,
        *,
        reap_once: Callable[[], object],
        cleanup_once: Callable[[], object],
        heartbeat: HeartbeatWriter,
        reap_interval_s: float = REAP_INTERVAL_S,
        cleanup_interval_s: float = CLEANUP_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._reap_once = reap_once
        self._cleanup_once = cleanup_once
        self._heartbeat = heartbeat
        self._reap_interval_s = reap_interval_s
        self._cleanup_interval_s = cleanup_interval_s
        self._clock = clock

    def run(self, stop: threading.Event) -> None:
        next_reap = next_cleanup = self._clock()
        while not stop.is_set():
            now = self._clock()
            if now >= next_reap:
                self._pass("reap", self._reap_once, record=True)
                next_reap = now + self._reap_interval_s
            if now >= next_cleanup:
                self._pass("media_cleanup", self._cleanup_once, record=False)
                next_cleanup = now + self._cleanup_interval_s
            stop.wait(max(0.0, min(next_reap, next_cleanup) - self._clock()))

    def once(self) -> bool:
        """One reaper pass and one clean-up pass; True when both succeeded."""
        reaped = self._pass("reap", self._reap_once, record=True)
        cleaned = self._pass("media_cleanup", self._cleanup_once, record=False)
        return reaped and cleaned

    def _pass(self, name: str, work: Callable[[], object], *, record: bool) -> bool:
        try:
            work()
        except (DBAPIError, StorageError, OSError) as exc:
            logger.error("maintenance_pass_failed", task=name, error_type=type(exc).__name__)
            if record:
                self._heartbeat.failure(type(exc).__name__)
            return False
        if record:
            self._heartbeat.success()
        return True


def check(settings: Settings, *, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> int:
    """Health check (separate process). Prints one JSON line; exit 0 healthy, 1 unhealthy,
    2 degraded."""
    heartbeat, problem = read_heartbeat(settings.maintenance_heartbeat_file)
    status, problems = "healthy", []
    if heartbeat is None:
        status, problems = "unhealthy", [f"heartbeat {problem}"]
    elif heartbeat.state is not NotifierState.RUNNING:
        status, problems = "unhealthy", [f"state {heartbeat.state.value}"]
    elif now() - heartbeat.beat_at > timedelta(seconds=STALE_HEARTBEAT_S):
        status, problems = "unhealthy", ["heartbeat stale"]
    elif heartbeat.consecutive_failures:
        status, problems = "degraded", [f"{heartbeat.consecutive_failures} failed passes"]
    sys.stdout.write(json.dumps({"status": status, "problems": problems}) + "\n")
    return {"healthy": 0, "unhealthy": 1, "degraded": 2}[status]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="visioniq.worker.maintenance")
    parser.add_argument(
        "--check",
        action="store_true",
        help="health check (exit 0 healthy, 1 unhealthy, 2 degraded)",
    )
    parser.add_argument(
        "--once", action="store_true", help="one reaper and one clean-up pass, then exit"
    )
    args = parser.parse_args(argv)
    try:
        settings = get_worker_settings()
    except ConfigurationError as exc:
        raise SystemExit(f"{parser.prog}: {exc}") from None
    configure_logging(settings)
    if args.check:
        return check(settings)

    engine = create_sync_engine(settings, application_name="visioniq-maintenance")
    sessions = sessionmaker(engine, expire_on_commit=False, autoflush=False)
    storage = LocalStorage(settings.media_root, min_free_bytes=settings.media_min_free_bytes)
    heartbeat = HeartbeatWriter(settings.maintenance_heartbeat_file)
    heartbeat.start()
    maintenance = Maintenance(
        reap_once=lambda: reap(sessions, not_started_after_s=settings.analysis_not_started_after_s),
        cleanup_once=lambda: cleanup_with_lock(engine, lambda: _media_cleanup(settings, storage)),
        heartbeat=heartbeat,
    )
    if args.once:
        try:
            ok = maintenance.once()
        finally:
            engine.dispose()
        heartbeat.stopped()
        logger.info("maintenance_once_finished", ok=ok)
        return 0 if ok else 1
    stop = threading.Event()

    def request_stop(signum: int, _frame: FrameType | None) -> None:
        logger.info("maintenance_stopping", signal=signal.Signals(signum).name)
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    logger.info("maintenance_started", environment=settings.environment.value)
    try:
        maintenance.run(stop)
    except BaseException as exc:
        heartbeat.failed(type(exc).__name__)
        logger.exception("maintenance_crashed", error_type=type(exc).__name__)
        raise
    finally:
        engine.dispose()
    heartbeat.stopped()
    logger.info("maintenance_stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
