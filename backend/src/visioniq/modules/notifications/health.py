"""Notifier heartbeat, backlog check and health (security review F14; docs/deployment.md).

The running notifier records its state in a small JSON file after every pass of its loop
(:class:`HeartbeatWriter`). The health check, ``python -m visioniq.worker.outbox_dispatcher
--check``, is a separate process: it reads that file, queries the outbox backlog and combines both
(:func:`evaluate`) into one of three answers, also its exit code:

- ``healthy`` (0): the loop is alive and passing, the database answers, the backlog is normal;
- ``unhealthy`` (1): no heartbeat, a stale heartbeat (stuck, or killed without a clean
  shutdown), stopped, ended by an unexpected error, still starting, repeated database failures,
  or the database unreachable from the check;
- ``degraded`` (2): running, but email is not going out: the oldest due email has waited longer
  than ``VISIONIQ_NOTIFIER_BACKLOG_ALERT_AGE_S``, or at least
  ``VISIONIQ_NOTIFIER_FAILED_ALERT_COUNT`` emails failed permanently in the last 24 hours.

Inside the notifier, :class:`BacklogMonitor` checks the same thresholds every minute and logs
``notifier_backlog_alert`` (error) and ``notifier_backlog_cleared``, plus ``notifier_status``
every 15 minutes, so log-based alerting needs no extra service.

Nothing recorded or printed here is sensitive: states, timestamps, counts, a process ID and
exception type names. No addresses, links, tokens, hosts or settings.
"""

import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Final, Self

from visioniq.core.config import Settings
from visioniq.core.logging import get_logger
from visioniq.modules.notifications.deadline import DEFAULT_TIMING

logger = get_logger(__name__)

HEARTBEAT_VERSION: Final = 1
# A pass of the loop takes at most one send (60 s budget + 2 s kill grace), its finishing
# transaction and the 5 s poll wait. A heartbeat older than one lease (120 s) means the loop is
# stuck or the process is gone.
HEARTBEAT_STALE_AFTER_S: Final = DEFAULT_TIMING.lease_s
# Consecutive failed passes (database errors) after which a running notifier is unhealthy.
FAILURES_BEFORE_UNHEALTHY: Final = 3
BACKLOG_CHECK_INTERVAL_S: Final = 60.0
ALERT_REPEAT_S: Final = 900.0
STATUS_LOG_INTERVAL_S: Final = 900.0
_WRITE_FAILURE_LOG_INTERVAL_S: Final = 60.0


def utcnow() -> datetime:
    return datetime.now(UTC)


class NotifierState(StrEnum):
    STARTING = "starting"
    RUNNING = "running"
    STOPPED = "stopped"  # clean exit (SIGTERM/SIGINT)
    FAILED = "failed"  # ended by an unexpected exception


@dataclass(frozen=True, slots=True)
class Heartbeat:
    state: NotifierState
    pid: int
    started_at: datetime
    beat_at: datetime  # last pass of the loop, successful or not
    last_success_at: datetime | None  # last pass whose database work succeeded
    consecutive_failures: int
    last_error: str | None  # exception type name only
    stopped_at: datetime | None

    def to_json(self) -> str:
        data: dict[str, object] = {"version": HEARTBEAT_VERSION}
        for key, value in asdict(self).items():
            data[key] = value.isoformat() if isinstance(value, datetime) else value
        return json.dumps(data, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Raises ValueError (including json and type errors) for anything malformed."""
        try:
            data = json.loads(text)
            if data.get("version") != HEARTBEAT_VERSION:
                raise ValueError("unsupported heartbeat version")

            def when(key: str) -> datetime | None:
                value = data[key]
                return None if value is None else datetime.fromisoformat(value)

            started_at, beat_at = when("started_at"), when("beat_at")
            if started_at is None or beat_at is None:
                raise ValueError("missing timestamps")
            failures = data["consecutive_failures"]
            if not isinstance(failures, int) or isinstance(failures, bool) or failures < 0:
                raise ValueError("invalid failure count")
            last_error = data["last_error"]
            if last_error is not None and not isinstance(last_error, str):
                raise ValueError("invalid error type")
            return cls(
                state=NotifierState(data["state"]),
                pid=int(data["pid"]),
                started_at=started_at,
                beat_at=beat_at,
                last_success_at=when("last_success_at"),
                consecutive_failures=failures,
                last_error=last_error,
                stopped_at=when("stopped_at"),
            )
        except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
            raise ValueError("malformed heartbeat") from exc


def read_heartbeat(path: Path) -> tuple[Heartbeat | None, str | None]:
    """The recorded heartbeat, or ``None`` with the reason (missing, unreadable, malformed)."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, "missing"
    except OSError as exc:
        return None, f"unreadable ({type(exc).__name__})"
    try:
        return Heartbeat.from_json(text), None
    except ValueError:
        return None, "malformed"


class HeartbeatWriter:
    """Records the running notifier's state. Every write replaces the file atomically (a
    temporary file in the same directory, then an atomic rename), owner-only (0600, directory
    0700). A failed write is logged (at most once a minute) and never stops the notifier: the
    health check then reports a stale or missing heartbeat, which is the truth from outside."""

    def __init__(
        self,
        path: Path,
        *,
        clock: Callable[[], datetime] = utcnow,
        pid: int | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = path
        self._clock = clock
        self._pid = os.getpid() if pid is None else pid
        self._monotonic = monotonic
        self._current: Heartbeat | None = None
        self._next_failure_log = 0.0

    @property
    def path(self) -> Path:
        return self._path

    @property
    def current(self) -> Heartbeat | None:
        return self._current

    def start(self) -> Heartbeat | None:
        """Record "starting" and return the previous run's heartbeat, if there was one."""
        previous, _ = read_heartbeat(self._path)
        now = self._clock()
        self._record(
            Heartbeat(
                state=NotifierState.STARTING,
                pid=self._pid,
                started_at=now,
                beat_at=now,
                last_success_at=None,
                consecutive_failures=0,
                last_error=None,
                stopped_at=None,
            )
        )
        return previous

    def success(self) -> None:
        now = self._clock()
        self._update(
            state=NotifierState.RUNNING,
            beat_at=now,
            last_success_at=now,
            consecutive_failures=0,
        )

    def failure(self, error_type: str) -> None:
        current = self._require()
        self._update(
            beat_at=self._clock(),
            consecutive_failures=current.consecutive_failures + 1,
            last_error=error_type,
        )

    def stopped(self) -> None:
        now = self._clock()
        self._update(state=NotifierState.STOPPED, beat_at=now, stopped_at=now)

    def failed(self, error_type: str) -> None:
        now = self._clock()
        self._update(state=NotifierState.FAILED, beat_at=now, stopped_at=now, last_error=error_type)

    def _require(self) -> Heartbeat:
        if self._current is None:
            raise RuntimeError("HeartbeatWriter.start() was not called")
        return self._current

    def _update(self, **changes: object) -> None:
        self._record(replace(self._require(), **changes))  # type: ignore[arg-type]

    def _record(self, heartbeat: Heartbeat) -> None:
        self._current = heartbeat
        try:
            self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(
                dir=self._path.parent, prefix=f".{self._path.name}.", suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:  # mkstemp: mode 0600
                    handle.write(heartbeat.to_json())
                Path(temporary).replace(self._path)  # atomic on POSIX
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise
        except OSError as exc:
            now = self._monotonic()
            if now >= self._next_failure_log:
                self._next_failure_log = now + _WRITE_FAILURE_LOG_INTERVAL_S
                logger.error("notifier_heartbeat_write_failed", error_type=type(exc).__name__)


@dataclass(frozen=True, slots=True)
class Backlog:
    """The outbox as the check sees it (counts only)."""

    due: int  # pending and due now
    oldest_due_age_s: float | None  # how long the oldest due email has been waiting
    sending: int
    failed_24h: int  # failed permanently in the last 24 hours

    def as_log(self) -> dict[str, object]:
        age = None if self.oldest_due_age_s is None else round(self.oldest_due_age_s)
        return {
            "due": self.due,
            "oldest_due_age_s": age,
            "sending": self.sending,
            "failed_24h": self.failed_24h,
        }


@dataclass(frozen=True, slots=True)
class Thresholds:
    max_due_age_s: int
    failed_count: int

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(
            max_due_age_s=settings.notifier_backlog_alert_age_s,
            failed_count=settings.notifier_failed_alert_count,
        )


def backlog_problems(backlog: Backlog, thresholds: Thresholds) -> list[str]:
    problems = []
    age = backlog.oldest_due_age_s
    if age is not None and age > thresholds.max_due_age_s:
        problems.append(
            f"the oldest due email has waited {age:.0f} s (threshold {thresholds.max_due_age_s} s)"
        )
    if backlog.failed_24h >= thresholds.failed_count:
        problems.append(
            f"{backlog.failed_24h} email(s) failed permanently in the last 24 h "
            f"(threshold {thresholds.failed_count})"
        )
    return problems


class HealthStatus(StrEnum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


_EXIT_CODES: Final = {HealthStatus.HEALTHY: 0, HealthStatus.UNHEALTHY: 1, HealthStatus.DEGRADED: 2}


@dataclass(frozen=True, slots=True)
class Health:
    status: HealthStatus
    problems: tuple[str, ...]
    heartbeat: Heartbeat | None
    backlog: Backlog | None
    checked_at: datetime

    @property
    def exit_code(self) -> int:
        return _EXIT_CODES[self.status]

    def report(self) -> dict[str, object]:
        """The check's printed status: one JSON object, nothing sensitive."""
        heartbeat: dict[str, object] | None = None
        if self.heartbeat is not None:
            beat = self.heartbeat
            heartbeat = {
                "state": beat.state.value,
                "age_s": round((self.checked_at - beat.beat_at).total_seconds(), 1),
                "last_success_age_s": (
                    None
                    if beat.last_success_at is None
                    else round((self.checked_at - beat.last_success_at).total_seconds(), 1)
                ),
                "consecutive_failures": beat.consecutive_failures,
                "last_error": beat.last_error,
            }
        return {
            "status": self.status.value,
            "problems": list(self.problems),
            "heartbeat": heartbeat,
            "backlog": None if self.backlog is None else self.backlog.as_log(),
        }


def evaluate(
    heartbeat: Heartbeat | None,
    backlog: Backlog | None,
    *,
    now: datetime,
    thresholds: Thresholds,
    heartbeat_problem: str | None = None,
) -> Health:
    """Combine the heartbeat and the backlog into one answer (module docstring)."""
    unhealthy: list[str] = []
    if heartbeat is None:
        unhealthy.append(
            f"no heartbeat ({heartbeat_problem or 'missing'}): the notifier is not running, or "
            "cannot write its heartbeat file"
        )
    elif heartbeat.state is NotifierState.STOPPED:
        unhealthy.append("the notifier stopped")
    elif heartbeat.state is NotifierState.FAILED:
        unhealthy.append(f"the notifier ended after an unexpected error ({heartbeat.last_error})")
    else:
        age = (now - heartbeat.beat_at).total_seconds()
        if age > HEARTBEAT_STALE_AFTER_S:
            unhealthy.append(
                f"no heartbeat for {age:.0f} s (threshold {HEARTBEAT_STALE_AFTER_S:.0f} s): "
                "the loop is stuck or the process ended without a clean shutdown"
            )
        elif heartbeat.state is NotifierState.STARTING:
            unhealthy.append("the notifier is starting and has not completed a pass yet")
        if heartbeat.consecutive_failures >= FAILURES_BEFORE_UNHEALTHY:
            unhealthy.append(
                f"the last {heartbeat.consecutive_failures} passes failed ({heartbeat.last_error})"
            )
    degraded: list[str] = []
    if backlog is None:
        unhealthy.append("the outbox could not be read: the database is unreachable")
    else:
        degraded = backlog_problems(backlog, thresholds)
    status = (
        HealthStatus.UNHEALTHY
        if unhealthy
        else HealthStatus.DEGRADED
        if degraded
        else HealthStatus.HEALTHY
    )
    return Health(
        status=status,
        problems=tuple(unhealthy + degraded),
        heartbeat=heartbeat,
        backlog=backlog,
        checked_at=now,
    )


class BacklogMonitor:
    """Inside the running notifier: reads the backlog every :data:`BACKLOG_CHECK_INTERVAL_S`
    and logs alerts. Database errors propagate to the loop, which records a failed pass."""

    def __init__(
        self,
        read_backlog: Callable[[], Backlog],
        thresholds: Thresholds,
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read_backlog = read_backlog
        self._thresholds = thresholds
        self._monotonic = monotonic
        self._next_check = 0.0
        self._next_alert = 0.0
        self._next_status = 0.0
        self._alerting = False

    def maybe_check(self) -> None:
        now = self._monotonic()
        if now < self._next_check:
            return
        self._next_check = now + BACKLOG_CHECK_INTERVAL_S
        backlog = self._read_backlog()
        problems = backlog_problems(backlog, self._thresholds)
        if problems:
            if not self._alerting or now >= self._next_alert:
                logger.error("notifier_backlog_alert", problems=problems, **backlog.as_log())
                self._next_alert = now + ALERT_REPEAT_S
            self._alerting = True
        elif self._alerting:
            logger.info("notifier_backlog_cleared", **backlog.as_log())
            self._alerting = False
        if now >= self._next_status:
            logger.info("notifier_status", alerting=self._alerting, **backlog.as_log())
            self._next_status = now + STATUS_LOG_INTERVAL_S
