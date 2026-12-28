"""The consolidated ML runtime: ``python -m visioniq.worker.combined`` (scale-to-zero deployments).

One container runs the ML processes that Docker Compose runs as separate services, each still a
separate OS process with its own queue, concurrency and failure domain:

- ``jobs``: Celery, queues ``default`` and ``long``, concurrency 1 (analysis jobs);
- ``frame``: Celery, queue ``live``, concurrency 1 (single camera frames over HTTP);
- ``channel``: the camera WebSocket worker (:mod:`visioniq.worker.channel`);
- ``maintenance``: the reaper and media clean-up (:mod:`visioniq.worker.maintenance`). Running it
  here means a job orphaned by a crash is failed (``worker_lost``) within about a minute of the
  runtime coming back, instead of at the next scheduled sweep. Several maintenance instances are
  safe by design (compare-and-set reaper, advisory-locked clean-up). It records no activity, so it
  never keeps the runtime awake.

Isolation is unchanged: Celery's acks-late, reject-on-worker-lost, per-task time limits and job
claim tokens still apply per process, and a crash in one process does not stop the others. What
is shared is memory: checkpoints are memory-mapped read-only (``VISIONIQ_MODEL_MMAP``), so the
processes that load the same weights share one copy in the page cache.

The supervisor:

- starts the four, restarts any that exits unexpectedly (exponential back-off, 1 s to 60 s);
- forwards SIGTERM/SIGINT so Celery finishes its current task (warm shutdown) and the channel
  worker its current request, then waits up to ``--grace`` seconds before killing what remains
  (the platform's termination grace period must be longer). An interrupted job is redelivered
  (acks-late) or failed by the reaper; it is never reported as succeeded;
- in on-demand mode (``VISIONIQ_ML_ON_DEMAND``) renews the wake request while the runtime has
  work: queued or unacknowledged Celery messages, or recent activity recorded locally by the
  processes (``VISIONIQ_ML_ACTIVITY_FILE``). With nothing to do the request expires
  (``VISIONIQ_ML_IDLE_S``) and the autoscaler removes the replica after its cool-down;
- writes a heartbeat file for ``--check`` (exit 0 when the supervisor and all four are running).
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from visioniq.core.config import ConfigurationError, WorkerSettings, get_worker_settings
from visioniq.core.limits import record_runtime
from visioniq.core.logging import configure_logging, get_logger
from visioniq.worker.app import QUIET_WORKER_ARGS
from visioniq.worker.wake import activity_age_s, request_wake

logger = get_logger(__name__)

HEARTBEAT_FILE: Final = Path("/tmp/visioniq-combined.heartbeat")
STALE_S: Final = 90.0
BACKOFF_MIN_S: Final = 1.0
BACKOFF_MAX_S: Final = 60.0
HEALTHY_AFTER_S: Final = 300.0  # a child running this long resets its back-off
CELERY_QUEUES: Final = ("default", "long", "live")
UNACKED_KEY: Final = "unacked"  # kombu's Redis transport (default unacked_key)


def commands(settings: WorkerSettings, python: str = sys.executable) -> dict[str, list[str]]:
    celery = [python, "-m", "celery", "-A", "visioniq.worker.app:celery_app", "worker"]
    quiet = list(QUIET_WORKER_ARGS) if settings.celery_quiet else []
    return {
        "jobs": [*celery, "-Q", "default,long", "-c", "1", "-n", "jobs@%h", "-l", "WARNING"]
        + quiet,
        "frame": [*celery, "-Q", "live", "-c", "1", "-n", "frame@%h", "-l", "WARNING"] + quiet,
        "channel": [python, "-m", "visioniq.worker.channel"],
        "maintenance": [python, "-m", "visioniq.worker.maintenance"],
    }


@dataclass
class Child:
    name: str
    argv: list[str]
    process: subprocess.Popen[bytes] | None = None
    started_at: float = 0.0
    failures: int = 0
    restart_at: float = 0.0
    restarts: int = 0

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None


@dataclass
class Supervisor:
    argv: dict[str, list[str]]
    grace_s: float = 540.0
    clock: Callable[[], float] = time.monotonic
    spawn: Callable[[list[str]], subprocess.Popen[bytes]] = field(
        default=lambda argv: subprocess.Popen(argv)  # noqa: S603 - fixed argv, no shell
    )
    children: dict[str, Child] = field(init=False)
    stopping: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self) -> None:
        self.children = {name: Child(name, argv) for name, argv in self.argv.items()}

    def start(self) -> None:
        for child in self.children.values():
            self._spawn(child)

    def _spawn(self, child: Child) -> None:
        child.process = self.spawn(child.argv)
        child.started_at = self.clock()
        logger.info("ml_child_started", child=child.name, pid=child.process.pid)

    def tend(self) -> None:
        """Restart children that exited, with exponential back-off."""
        if self.stopping.is_set():
            return
        now = self.clock()
        for child in self.children.values():
            if child.running():
                if child.failures and now - child.started_at >= HEALTHY_AFTER_S:
                    child.failures = 0
                continue
            if child.process is not None and child.restart_at == 0.0:
                code = child.process.returncode
                child.failures += 1
                delay = min(BACKOFF_MAX_S, BACKOFF_MIN_S * 2 ** (child.failures - 1))
                child.restart_at = now + delay
                logger.warning(
                    "ml_child_exited", child=child.name, exit_code=code, restart_in_s=delay
                )
            if now >= child.restart_at:
                child.restart_at = 0.0
                child.restarts += 1
                self._spawn(child)

    def stop(self) -> None:
        """Warm shutdown: SIGTERM to every child, wait up to ``grace_s``, then SIGKILL."""
        self.stopping.set()
        for child in self.children.values():
            if child.running():
                assert child.process is not None
                child.process.send_signal(signal.SIGTERM)
        deadline = self.clock() + self.grace_s
        for child in self.children.values():
            if child.process is None:
                continue
            try:
                child.process.wait(timeout=max(0.0, deadline - self.clock()))
            except subprocess.TimeoutExpired:
                logger.warning("ml_child_killed", child=child.name)
                child.process.kill()
                child.process.wait()
        logger.info("ml_runtime_stopped")

    def all_running(self) -> bool:
        return all(child.running() for child in self.children.values())


@dataclass
class WakeKeeper:
    """On-demand mode: renew the wake request while the runtime has work."""

    redis: Any
    key: str
    ttl_s: int
    activity_file: Path
    max_busy_s: float
    clock: Callable[[], float] = time.monotonic
    busy_since: float | None = None
    queues: tuple[str, ...] = CELERY_QUEUES
    unacked_key: str = UNACKED_KEY
    settings: Any = None  # with ml_monthly_runtime_budget_s: meter the uptime
    metered_at: float | None = None

    def meter(self) -> bool:
        """Add the uptime since the last check to this month's runtime counter (busy or idle:
        both are billed). False once the month's runtime time is used."""
        if self.settings is None or self.settings.ml_monthly_runtime_budget_s is None:
            return True
        now = self.clock()
        elapsed = 0.0 if self.metered_at is None else now - self.metered_at
        self.metered_at = now
        return record_runtime(self.redis, self.settings, elapsed)

    def busy(self) -> bool:
        if activity_age_s(self.activity_file) < self.ttl_s / 2:
            return True
        pipe = self.redis.pipeline(transaction=False)
        for queue in self.queues:
            pipe.llen(queue)
        pipe.hlen(self.unacked_key)
        return any(int(n) > 0 for n in pipe.execute())

    def check(self) -> bool:
        """One check; True if the wake request was renewed."""
        if not self.meter():
            # The wake request lapses and the platform scales the runtime in; the API refuses
            # new work and sends no wake-up until the month ends.
            logger.warning("ml_runtime_allowance_used")
            return False
        if not self.busy():
            self.busy_since = None
            return False
        now = self.clock()
        if self.busy_since is None:
            self.busy_since = now
        if now - self.busy_since > self.max_busy_s:
            # Never keep a replica for ever: a message that kills its worker on every delivery
            # would otherwise look busy indefinitely. The reaper fails such jobs.
            logger.error("ml_busy_limit_reached", busy_s=int(now - self.busy_since))
            return False
        request_wake(self.redis, self.key, self.ttl_s)
        return True


def check() -> int:
    """Health check (separate process): heartbeat fresh and all children running."""
    try:
        beat = json.loads(HEARTBEAT_FILE.read_text())
    except (OSError, ValueError):
        sys.stdout.write('{"status": "unhealthy", "problems": ["heartbeat missing"]}\n')
        return 1
    problems = []
    if time.time() - float(beat.get("at", 0)) > STALE_S:
        problems.append("heartbeat stale")
    if not beat.get("all_running"):
        problems.append("child not running")
    status = "unhealthy" if problems else "healthy"
    sys.stdout.write(json.dumps({"status": status, "problems": problems}) + "\n")
    return 1 if problems else 0


def _beat(supervisor: Supervisor) -> None:
    payload = {
        "at": time.time(),
        "all_running": supervisor.all_running(),
        "restarts": {c.name: c.restarts for c in supervisor.children.values()},
    }
    tmp = HEARTBEAT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, HEARTBEAT_FILE)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m visioniq.worker.combined", description=__doc__)
    parser.add_argument("--check", action="store_true", help="health check (exit 0 healthy)")
    parser.add_argument(
        "--grace",
        type=float,
        default=540.0,
        help="seconds to wait for children after SIGTERM before killing them",
    )
    parser.add_argument("--check-interval", type=float, default=60.0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.check:
        return check()
    try:
        settings = get_worker_settings()
    except ConfigurationError as exc:
        raise SystemExit(f"{parser.prog}: {exc}") from None
    configure_logging(settings)
    os.environ.setdefault("VISIONIQ_MODEL_MMAP", "1")
    supervisor = Supervisor(commands(settings), grace_s=args.grace)
    keeper: WakeKeeper | None = None
    if settings.ml_on_demand:
        from redis import Redis

        keeper = WakeKeeper(
            Redis.from_url(str(settings.redis_url), socket_timeout=5, socket_connect_timeout=2),
            settings.ml_wake_key,
            settings.ml_idle_s,
            settings.ml_activity_file,
            settings.ml_max_busy_s,
            settings=settings,
        )
    stop = threading.Event()

    def request_stop(signum: int, _frame: Any) -> None:
        logger.info("ml_runtime_stopping", signal=signal.Signals(signum).name)
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    supervisor.start()
    logger.info("ml_runtime_started", on_demand=settings.ml_on_demand)
    next_check = 0.0
    while not stop.is_set():
        supervisor.tend()
        _beat(supervisor)
        if keeper is not None and time.monotonic() >= next_check:
            try:
                keeper.check()
            except Exception as exc:  # Redis unavailable: the request expires; work is kept
                logger.warning("ml_wake_check_failed", error_type=type(exc).__name__)
            next_check = time.monotonic() + args.check_interval
        stop.wait(1.0)
    supervisor.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
