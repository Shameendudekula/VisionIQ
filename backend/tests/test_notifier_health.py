"""Notifier heartbeat, backlog check and health (security review F14).

Unit tests use a fake clock and no database; integration tests use visioniq_test; the process
tests start the real notifier and run the real ``--check`` command next to it.
"""

import json
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from tests.auth_support import sql
from tests.conftest import TEST_DATABASE_URL, LogReader, make_notifier_settings
from tests.dispatch_support import ScriptedSender, make_dispatcher, new_registration
from visioniq.modules.notifications import repository
from visioniq.modules.notifications.deadline import DEFAULT_TIMING
from visioniq.modules.notifications.health import (
    ALERT_REPEAT_S,
    BACKLOG_CHECK_INTERVAL_S,
    HEARTBEAT_STALE_AFTER_S,
    Backlog,
    BacklogMonitor,
    HealthStatus,
    Heartbeat,
    HeartbeatWriter,
    NotifierState,
    Thresholds,
    evaluate,
    read_heartbeat,
)
from visioniq.worker import outbox_dispatcher

T0 = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)
THRESHOLDS = Thresholds(max_due_age_s=600, failed_count=1)
QUIET = Backlog(due=0, oldest_due_age_s=None, sending=0, failed_24h=0)
HEARTBEAT_KEYS = {
    "version",
    "state",
    "pid",
    "started_at",
    "beat_at",
    "last_success_at",
    "consecutive_failures",
    "last_error",
    "stopped_at",
}


class FakeClock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def _file(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    assert set(data) == HEARTBEAT_KEYS  # nothing else is ever recorded
    return data


# ── Heartbeat file ────────────────────────────────────────────


def test_the_heartbeat_records_the_lifecycle(tmp_path: Path) -> None:
    clock = FakeClock()
    path = tmp_path / "notifier" / "heartbeat.json"
    writer = HeartbeatWriter(path, clock=clock, pid=4242)

    assert writer.start() is None  # no previous run
    assert _file(path)["state"] == "starting"
    clock.advance(5)
    writer.success()
    data = _file(path)
    assert data["state"] == "running"
    assert data["beat_at"] == data["last_success_at"] == (T0 + timedelta(seconds=5)).isoformat()
    assert data["pid"] == 4242

    clock.advance(5)
    writer.failure("OperationalError")
    clock.advance(5)
    writer.failure("OperationalError")
    data = _file(path)
    assert data["consecutive_failures"] == 2
    assert data["last_error"] == "OperationalError"
    assert data["last_success_at"] == (T0 + timedelta(seconds=5)).isoformat()  # unchanged
    assert data["beat_at"] == (T0 + timedelta(seconds=15)).isoformat()

    writer.success()
    assert _file(path)["consecutive_failures"] == 0
    clock.advance(1)
    writer.stopped()
    data = _file(path)
    assert data["state"] == "stopped"
    assert data["stopped_at"] == (T0 + timedelta(seconds=16)).isoformat()


def test_an_unexpected_end_is_recorded_as_failed(tmp_path: Path) -> None:
    writer = HeartbeatWriter(tmp_path / "hb.json", clock=FakeClock())
    writer.start()
    writer.failed("RuntimeError")
    data = _file(tmp_path / "hb.json")
    assert data["state"] == "failed"
    assert data["last_error"] == "RuntimeError"


def test_the_heartbeat_file_is_owner_only_and_replaced_atomically(tmp_path: Path) -> None:
    path = tmp_path / "private" / "heartbeat.json"
    writer = HeartbeatWriter(path, clock=FakeClock())
    writer.start()
    for _ in range(20):
        writer.success()

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert sorted(p.name for p in path.parent.iterdir()) == ["heartbeat.json"]  # no temp files


def test_start_returns_the_previous_runs_heartbeat(tmp_path: Path) -> None:
    path = tmp_path / "hb.json"
    first = HeartbeatWriter(path, clock=FakeClock(), pid=1)
    first.start()
    first.success()  # then killed: never recorded a stop

    previous = HeartbeatWriter(path, clock=FakeClock(), pid=2).start()

    assert previous is not None
    assert previous.state is NotifierState.RUNNING
    assert previous.pid == 1
    assert _file(path)["pid"] == 2


def test_a_heartbeat_that_cannot_be_written_is_logged_and_never_stops_the_notifier(
    tmp_path: Path, json_logs: LogReader
) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    ticks = iter([0.0, 1.0, 61.0])
    writer = HeartbeatWriter(blocker / "hb.json", clock=FakeClock(), monotonic=lambda: next(ticks))

    writer.start()
    writer.success()  # second failure within a minute: not logged again
    writer.success()  # a minute later: logged again

    failures = [e for e in json_logs() if e["event"] == "notifier_heartbeat_write_failed"]
    assert len(failures) == 2
    # Only the exception type is logged (which one depends on where the path is blocked).
    assert {e["error_type"] for e in failures} <= {"FileExistsError", "NotADirectoryError"}
    assert writer.current is not None
    assert writer.current.state is NotifierState.RUNNING


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (None, "missing"),
        ("not json", "malformed"),
        ('{"version": 99}', "malformed"),
        ('{"version": 1, "state": "running"}', "malformed"),
        ("[]", "malformed"),
    ],
)
def test_unusable_heartbeat_files_are_reported_as_such(
    tmp_path: Path, content: str | None, reason: str
) -> None:
    path = tmp_path / "hb.json"
    if content is not None:
        path.write_text(content)
    assert read_heartbeat(path) == (None, reason)


# ── Evaluation ────────────────────────────────────────────────


def _beat(state: NotifierState = NotifierState.RUNNING, *, age_s: float = 1, **changes: object):  # type: ignore[no-untyped-def]
    values: dict[str, object] = {
        "state": state,
        "pid": 1,
        "started_at": T0 - timedelta(hours=1),
        "beat_at": T0 - timedelta(seconds=age_s),
        "last_success_at": T0 - timedelta(seconds=age_s),
        "consecutive_failures": 0,
        "last_error": None,
        "stopped_at": None,
    }
    values.update(changes)
    return Heartbeat(**values)  # type: ignore[arg-type]


def test_a_running_notifier_with_a_normal_backlog_is_healthy() -> None:
    health = evaluate(_beat(), QUIET, now=T0, thresholds=THRESHOLDS)
    assert health.status is HealthStatus.HEALTHY
    assert health.exit_code == 0
    assert health.problems == ()


@pytest.mark.parametrize(
    ("heartbeat", "backlog", "expected"),
    [
        (None, QUIET, "no heartbeat"),
        (_beat(age_s=HEARTBEAT_STALE_AFTER_S + 1), QUIET, "no heartbeat for"),
        (_beat(NotifierState.STARTING), QUIET, "starting"),
        (_beat(NotifierState.STOPPED, stopped_at=T0), QUIET, "stopped"),
        (_beat(NotifierState.FAILED, last_error="RuntimeError"), QUIET, "RuntimeError"),
        (_beat(consecutive_failures=3, last_error="OperationalError"), QUIET, "passes failed"),
        (_beat(), None, "database is unreachable"),
    ],
)
def test_the_notifier_is_unhealthy_whenever_it_is_not_doing_its_job(
    heartbeat: Heartbeat | None, backlog: Backlog | None, expected: str
) -> None:
    health = evaluate(heartbeat, backlog, now=T0, thresholds=THRESHOLDS)
    assert health.status is HealthStatus.UNHEALTHY
    assert health.exit_code == 1
    assert any(expected in problem for problem in health.problems), health.problems


def test_two_failed_passes_are_tolerated_and_a_fresh_heartbeat_is_not_stale() -> None:
    beat = _beat(age_s=HEARTBEAT_STALE_AFTER_S - 1, consecutive_failures=2)
    assert evaluate(beat, QUIET, now=T0, thresholds=THRESHOLDS).status is HealthStatus.HEALTHY


@pytest.mark.parametrize(
    ("backlog", "expected"),
    [
        (Backlog(due=3, oldest_due_age_s=601, sending=1, failed_24h=0), "has waited 601 s"),
        (Backlog(due=0, oldest_due_age_s=None, sending=0, failed_24h=1), "1 email(s) failed"),
    ],
)
def test_a_backlog_over_a_threshold_is_degraded(backlog: Backlog, expected: str) -> None:
    health = evaluate(_beat(), backlog, now=T0, thresholds=THRESHOLDS)
    assert health.status is HealthStatus.DEGRADED
    assert health.exit_code == 2
    assert any(expected in problem for problem in health.problems)


def test_backlog_thresholds_are_strict_limits() -> None:
    at_limit = Backlog(due=1, oldest_due_age_s=600, sending=0, failed_24h=0)
    assert evaluate(_beat(), at_limit, now=T0, thresholds=THRESHOLDS).status is HealthStatus.HEALTHY
    lenient = Thresholds(max_due_age_s=600, failed_count=5)
    some_failed = Backlog(due=0, oldest_due_age_s=None, sending=0, failed_24h=4)
    assert evaluate(_beat(), some_failed, now=T0, thresholds=lenient).exit_code == 0


def test_unhealthy_outranks_degraded_and_lists_every_problem() -> None:
    backlog = Backlog(due=1, oldest_due_age_s=900, sending=0, failed_24h=0)
    health = evaluate(None, backlog, now=T0, thresholds=THRESHOLDS)
    assert health.status is HealthStatus.UNHEALTHY
    assert len(health.problems) == 2


def test_the_report_holds_states_ages_and_counts_only() -> None:
    beat = _beat(age_s=4.25, consecutive_failures=1, last_error="OperationalError")
    report = evaluate(beat, QUIET, now=T0, thresholds=THRESHOLDS).report()
    assert set(report) == {"status", "problems", "heartbeat", "backlog"}
    assert report["heartbeat"] == {
        "state": "running",
        "age_s": 4.2,
        "last_success_age_s": 4.2,
        "consecutive_failures": 1,
        "last_error": "OperationalError",
    }
    assert report["backlog"] == {"due": 0, "oldest_due_age_s": None, "sending": 0, "failed_24h": 0}
    json.dumps(report)  # serialisable as printed


# ── Backlog monitor (inside the running notifier) ─────────────


def test_the_monitor_alerts_once_per_quarter_hour_and_reports_recovery(
    json_logs: LogReader,
) -> None:
    clock = [0.0]
    reads: list[Backlog] = []
    old = Backlog(due=2, oldest_due_age_s=700, sending=0, failed_24h=0)
    queue = iter([old, old, old, QUIET])

    def read() -> Backlog:
        reads.append(next(queue))
        return reads[-1]

    monitor = BacklogMonitor(read, THRESHOLDS, monotonic=lambda: clock[0])
    monitor.maybe_check()  # t=0: alert
    clock[0] = BACKLOG_CHECK_INTERVAL_S / 2
    monitor.maybe_check()  # too soon: no read
    clock[0] = BACKLOG_CHECK_INTERVAL_S
    monitor.maybe_check()  # still old: no repeated alert yet
    clock[0] = ALERT_REPEAT_S
    monitor.maybe_check()  # 15 minutes later: alert again
    clock[0] = ALERT_REPEAT_S + BACKLOG_CHECK_INTERVAL_S
    monitor.maybe_check()  # back to normal

    events = [e for e in json_logs() if e["event"].startswith("notifier_")]
    names = [e["event"] for e in events]
    assert len(reads) == 4
    assert names.count("notifier_backlog_alert") == 2
    assert names.count("notifier_backlog_cleared") == 1
    assert names.count("notifier_status") == 2  # at start and after 15 minutes
    alert = next(e for e in events if e["event"] == "notifier_backlog_alert")
    assert alert["level"] == "error"
    assert alert["oldest_due_age_s"] == 700
    assert alert["due"] == 2


# ── Backlog query and the check (visioniq_test) ───────────────


@pytest.mark.integration
def test_the_backlog_counts_due_sending_and_recent_failures(
    sessions: sessionmaker[Session],
) -> None:
    ids = {
        name: new_registration(f"{name}@example.com")[1]
        for name in ("due", "later", "sending", "failed_recent", "failed_old", "sent")
    }
    sql(
        "UPDATE email_outbox SET next_attempt_at = now() - interval '700 seconds' WHERE id = :i",
        i=ids["due"],
    )
    sql(
        "UPDATE email_outbox SET next_attempt_at = now() + interval '1 hour' WHERE id = :i",
        i=ids["later"],
    )
    sql(
        "UPDATE email_outbox SET status = 'sending', lease_token = gen_random_uuid(), "
        "lease_expires_at = now() + interval '2 minutes' WHERE id = :i",
        i=ids["sending"],
    )
    for name, finished in (("failed_recent", "1 hour"), ("failed_old", "30 hours")):
        sql(
            "UPDATE email_outbox SET status = 'failed', last_error = 'permanent', "  # noqa: S608
            f"finished_at = now() - interval '{finished}' WHERE id = :i",
            i=ids[name],
        )
    sql(
        "UPDATE email_outbox SET status = 'sent', sent_at = now(), finished_at = now() "
        "WHERE id = :i",
        i=ids["sent"],
    )

    with sessions.begin() as session:
        backlog = repository.backlog(session)

    assert backlog.due == 1
    assert backlog.oldest_due_age_s is not None
    assert 699 <= backlog.oldest_due_age_s < 760
    assert backlog.sending == 1
    assert backlog.failed_24h == 1  # the 30-hour-old failure no longer counts


@pytest.mark.integration
def test_the_check_reports_a_stalled_backlog_as_degraded(
    tmp_path: Path, sessions: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    settings = make_notifier_settings(tmp_path)
    writer = HeartbeatWriter(settings.notifier_heartbeat_file)
    writer.start()
    writer.success()
    _, event_id = new_registration()
    assert outbox_dispatcher.check(settings) == 0
    sql(
        "UPDATE email_outbox SET next_attempt_at = now() - interval '11 minutes' WHERE id = :i",
        i=event_id,
    )
    capsys.readouterr()

    assert outbox_dispatcher.check(settings) == 2
    status = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert status["status"] == "degraded"
    assert status["backlog"]["due"] == 1
    assert "pending@example.com" not in json.dumps(status)


class FailingDispatcher:
    """Stands in for a dispatcher whose database is down."""

    timing = DEFAULT_TIMING

    def __init__(self) -> None:
        self.calls = 0

    def housekeeping(self) -> None:
        self.calls += 1
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    def dispatch_once(self) -> int:  # pragma: no cover - housekeeping fails first
        return 0


def test_database_errors_are_recorded_as_failed_passes(tmp_path: Path) -> None:
    writer = HeartbeatWriter(tmp_path / "hb.json")
    writer.start()
    dispatcher = FailingDispatcher()
    stop = threading.Event()
    runner = threading.Thread(
        target=outbox_dispatcher.run,
        args=(dispatcher, stop),
        kwargs={"heartbeat": writer},
    )
    runner.start()
    deadline = time.monotonic() + 5
    while dispatcher.calls == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()
    runner.join(10)

    data = _file(tmp_path / "hb.json")
    assert data["consecutive_failures"] >= 1
    assert data["last_error"] == "OperationalError"
    assert data["state"] == "starting"  # never completed a pass
    assert data["last_success_at"] is None


# ── The real process and the real --check command ─────────────


def _env(tmp_path: Path) -> dict[str, str]:
    import os

    return {
        "PGOPTIONS": os.environ.get("PGOPTIONS", ""),
        "PATH": os.environ.get("PATH", ""),
        "VISIONIQ_ENVIRONMENT": "development",
        "VISIONIQ_DATABASE_URL": TEST_DATABASE_URL,
        "VISIONIQ_EMAIL_BACKEND": "file",
        "VISIONIQ_EMAIL_FILE_DIR": str(tmp_path / "mail"),
        "VISIONIQ_LOG_FORMAT": "json",
        "PYTHONUNBUFFERED": "1",
    }


def _check(tmp_path: Path) -> tuple[int, dict[str, object]]:
    result = subprocess.run(
        [sys.executable, "-m", "visioniq.worker.outbox_dispatcher", "--check"],
        cwd=tmp_path,  # the default heartbeat path, var/notifier/heartbeat.json, is relative
        env=_env(tmp_path),
        capture_output=True,
        timeout=30,
        check=False,
    )
    return result.returncode, json.loads(result.stdout.splitlines()[-1])


@pytest.fixture
def notifier(tmp_path: Path, clean_database: None) -> Iterator[subprocess.Popen[bytes]]:
    process = subprocess.Popen(
        [sys.executable, "-m", "visioniq.worker.outbox_dispatcher"],
        cwd=tmp_path,
        env=_env(tmp_path),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        yield process
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(10)


def _wait_until_healthy(tmp_path: Path) -> dict[str, object]:
    deadline = time.monotonic() + 20
    while True:
        code, status = _check(tmp_path)
        if code == 0 or time.monotonic() > deadline:
            assert code == 0, status
            return status
        time.sleep(0.2)


@pytest.mark.integration
def test_a_live_notifier_is_healthy_and_reports_its_clean_shutdown(
    tmp_path: Path, notifier: subprocess.Popen[bytes]
) -> None:
    status = _wait_until_healthy(tmp_path)
    assert status["status"] == "healthy"
    assert status["heartbeat"]["state"] == "running"  # type: ignore[index]

    notifier.send_signal(signal.SIGTERM)
    assert notifier.wait(20) == 0

    code, status = _check(tmp_path)
    assert code == 1
    assert status["heartbeat"]["state"] == "stopped"  # type: ignore[index]
    assert status["problems"] == ["the notifier stopped"]


@pytest.mark.integration
def test_a_killed_notifier_is_detected(tmp_path: Path, notifier: subprocess.Popen[bytes]) -> None:
    _wait_until_healthy(tmp_path)
    notifier.kill()  # SIGKILL: no chance to record anything
    notifier.wait(10)
    heartbeat, _ = read_heartbeat(tmp_path / "var" / "notifier" / "heartbeat.json")
    assert heartbeat is not None
    assert heartbeat.state is NotifierState.RUNNING  # left behind by the dead process
    # Seen from outside once the heartbeat is older than one lease, i.e. stale:
    later = heartbeat.beat_at + timedelta(seconds=HEARTBEAT_STALE_AFTER_S + 1)
    assert evaluate(heartbeat, QUIET, now=later, thresholds=THRESHOLDS).exit_code == 1

    # And the next start says so in its logs.
    restarted = subprocess.Popen(
        [sys.executable, "-m", "visioniq.worker.outbox_dispatcher"],
        cwd=tmp_path,
        env=_env(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        assert restarted.stdout is not None
        events: list[dict[str, object]] = []
        while not any(e.get("event") == "notifier_started" for e in events):
            line = restarted.stdout.readline()
            assert line, f"notifier exited early: {events}"
            if line.startswith(b"{"):
                events.append(json.loads(line))
        restarted.send_signal(signal.SIGTERM)
        restarted.communicate(timeout=20)
    finally:
        if restarted.poll() is None:
            restarted.kill()
        restarted.wait(10)
    unclean = [e for e in events if e["event"] == "notifier_previous_run_unclean"]
    assert len(unclean) == 1
    assert unclean[0]["previous_state"] == "running"
    assert unclean[0]["level"] == "warning"


@pytest.mark.integration
def test_a_successful_pass_records_a_running_heartbeat(
    tmp_path: Path, sessions: sessionmaker[Session]
) -> None:
    """In process (the subprocess tests cover the real entry point): every completed pass
    advances the heartbeat and marks it running."""
    writer = HeartbeatWriter(tmp_path / "hb.json")
    writer.start()
    dispatcher = make_dispatcher(sessions, ScriptedSender())
    stop = threading.Event()
    runner = threading.Thread(
        target=outbox_dispatcher.run, args=(dispatcher, stop), kwargs={"heartbeat": writer}
    )
    runner.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if (writer.current is not None) and writer.current.state is NotifierState.RUNNING:
            break
        time.sleep(0.02)
    stop.set()
    runner.join(10)

    data = _file(tmp_path / "hb.json")
    assert data["state"] == "running"
    assert data["last_success_at"] is not None
    assert data["consecutive_failures"] == 0
    status = evaluate(
        read_heartbeat(tmp_path / "hb.json")[0],
        QUIET,
        now=datetime.fromisoformat(data["beat_at"]),
        thresholds=THRESHOLDS,
    )
    assert status.exit_code == 0
