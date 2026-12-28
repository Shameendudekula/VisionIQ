"""The maintenance process (B9; owner decision C): its schedule, failure handling, health check,
the clean-up's advisory lock, and the real process end to end (visioniq_test, a temporary media
root): it reaps a stale job, removes an orphaned media object, and stops cleanly on SIGTERM.
"""

import itertools
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import NullPool

from tests.analysis_support import World, wait_for
from tests.conftest import TEST_DATABASE_URL, TEST_REDIS_URL, make_settings
from visioniq.modules.media.cleanup import CleanupReport
from visioniq.modules.notifications.health import HeartbeatWriter, NotifierState, read_heartbeat
from visioniq.storage.keys import media_original_key
from visioniq.worker import maintenance
from visioniq.worker.maintenance import CLEANUP_LOCK_KEY, Maintenance, cleanup_with_lock

BACKEND = Path(__file__).resolve().parents[1]


class FakeTime:
    """A clock and a stop event that advance together: waiting moves the clock forward."""

    def __init__(self, until_s: float) -> None:
        self.now = 0.0
        self.until_s = until_s
        self.stop = self

    def __call__(self) -> float:
        return self.now

    def is_set(self) -> bool:
        return self.now >= self.until_s

    def wait(self, timeout: float | None = None) -> bool:
        self.now += timeout or 0.0
        return self.is_set()


def test_the_reaper_runs_every_30_s_and_the_cleanup_every_hour(tmp_path: Path) -> None:
    clock = FakeTime(until_s=2 * 3600 + 1)
    reaps: list[float] = []
    cleanups: list[float] = []
    heartbeat = HeartbeatWriter(tmp_path / "heartbeat.json", clock=lambda: datetime.now(UTC))
    heartbeat.start()

    Maintenance(
        reap_once=lambda: reaps.append(clock()),
        cleanup_once=lambda: cleanups.append(clock()),
        heartbeat=heartbeat,
        clock=clock,
    ).run(clock)  # type: ignore[arg-type]

    assert cleanups == [0.0, 3600.0, 7200.0]
    assert len(reaps) == 2 * 3600 // 30 + 1
    assert all(b - a == 30 for a, b in itertools.pairwise(reaps))
    current = heartbeat.current
    assert current is not None
    assert current.state is NotifierState.RUNNING


def test_failed_passes_are_recorded_and_never_stop_the_loop(tmp_path: Path) -> None:
    clock = FakeTime(until_s=95)
    outcomes = iter([OperationalError("x", {}, Exception()), None, OSError(5, "io"), None])
    heartbeat = HeartbeatWriter(tmp_path / "heartbeat.json")
    heartbeat.start()
    failures: list[int] = []

    def reap() -> None:
        outcome = next(outcomes)
        if outcome is not None:
            raise outcome

    def record_failures() -> None:
        current = heartbeat.current
        failures.append(current.consecutive_failures if current else -1)

    def cleanup() -> None:
        raise OSError(13, "denied")  # the clean-up failing never affects the reaper's heartbeat

    original_success = heartbeat.success

    def success_and_record() -> None:
        original_success()
        record_failures()

    heartbeat.success = success_and_record  # type: ignore[method-assign]
    Maintenance(reap_once=reap, cleanup_once=cleanup, heartbeat=heartbeat, clock=clock).run(clock)  # type: ignore[arg-type]

    current = heartbeat.current
    assert current is not None
    assert failures == [0, 0]  # each success resets the count
    assert current.consecutive_failures == 0


def _heartbeat_file(tmp_path: Path, **changes: object) -> Path:
    path = tmp_path / "heartbeat.json"
    writer = HeartbeatWriter(path)
    writer.start()
    writer.success()
    for key, value in changes.items():
        data = json.loads(path.read_text())
        data[key] = value.isoformat() if isinstance(value, datetime) else value
        path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, 0),
        ({"consecutive_failures": 2}, 2),
        ({"state": "stopped"}, 1),
        ({"state": "failed"}, 1),
        ({"beat_at": datetime.now(UTC) - timedelta(minutes=5)}, 1),
    ],
)
def test_the_health_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], changes: dict[str, object], expected: int
) -> None:
    path = _heartbeat_file(tmp_path, **changes)
    settings = make_settings(tmp_path, maintenance_heartbeat_file=path)

    assert maintenance.check(settings) == expected
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == {0: "healthy", 1: "unhealthy", 2: "degraded"}[expected]


def test_the_health_check_without_a_heartbeat(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = make_settings(tmp_path, maintenance_heartbeat_file=tmp_path / "missing.json")
    assert maintenance.check(settings) == 1
    assert json.loads(capsys.readouterr().out)["problems"] == ["heartbeat missing"]


@pytest.mark.integration
def test_only_one_instance_cleans_up_at_a_time(migrated_database_url: str) -> None:
    engine = create_engine(migrated_database_url, poolclass=NullPool)
    holder = create_engine(migrated_database_url, poolclass=NullPool).connect()
    runs: list[int] = []
    report = CleanupReport(orphans_removed=0, temporary_files_removed=0)

    def run_cleanup() -> CleanupReport:
        runs.append(1)
        return report

    try:
        assert holder.scalar(text("SELECT pg_try_advisory_lock(:k)"), {"k": CLEANUP_LOCK_KEY})
        assert cleanup_with_lock(engine, run_cleanup) is None
        assert runs == []
        holder.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": CLEANUP_LOCK_KEY})

        assert cleanup_with_lock(engine, run_cleanup) == report
        assert runs == [1]
        # Released afterwards: another instance can take it.
        assert holder.scalar(text("SELECT pg_try_advisory_lock(:k)"), {"k": CLEANUP_LOCK_KEY})
        holder.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": CLEANUP_LOCK_KEY})
    finally:
        holder.close()
        engine.dispose()


@pytest.mark.integration
def test_the_process_reaps_cleans_up_and_stops_cleanly(world: World, tmp_path: Path) -> None:
    stale = world.insert_job()
    world.sql(
        "UPDATE analysis_jobs SET status = 'running', claim_token = gen_random_uuid(), "
        "started_at = now() - interval '5 minutes', heartbeat_at = now() - interval '5 minutes', "
        "deadline_at = now() + interval '5 minutes' WHERE id = :j",
        j=stale,
    )
    orphan_id = uuid.uuid4()
    orphan = media_original_key(world.workspace_id, orphan_id, "png")
    world.storage.write(orphan, [b"orphan"], max_bytes=10)
    orphan_path = world.root.joinpath(*orphan.parts)
    two_hours_ago = time.time() - 2 * 3600
    os.utime(orphan_path, (two_hours_ago, two_hours_ago))
    heartbeat = tmp_path / "maintenance-heartbeat.json"
    workdir = tmp_path / "workdir"  # no .env here
    workdir.mkdir()
    environment = {
        "PGOPTIONS": os.environ.get("PGOPTIONS", ""),
        "PATH": os.environ["PATH"],
        "VISIONIQ_DATABASE_URL": TEST_DATABASE_URL,
        "VISIONIQ_REDIS_URL": TEST_REDIS_URL,
        "VISIONIQ_MEDIA_ROOT": str(world.root),
        "VISIONIQ_MEDIA_MIN_FREE_BYTES": str(64 * 1024 * 1024),
        "VISIONIQ_MAINTENANCE_HEARTBEAT_FILE": str(heartbeat),
        "VISIONIQ_LOG_FORMAT": "json",
    }
    # The rule for entry-point tests: prove in-process that this environment reaches the test
    # database, and nothing else, before starting the process.
    from sqlalchemy.engine import make_url

    assert (make_url(environment["VISIONIQ_DATABASE_URL"]).database or "").endswith("_test")
    process = subprocess.Popen(
        [sys.executable, "-m", "visioniq.worker.maintenance"],
        cwd=workdir,
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert wait_for(
            lambda: (
                (beat := read_heartbeat(heartbeat)[0]) is not None
                and beat.state is NotifierState.RUNNING
            ),
            timeout_s=30,
        ), "the maintenance process never recorded a pass"
        assert wait_for(
            lambda: (j := world.job(stale)) is not None and j.status == "failed", timeout_s=30
        )
        assert wait_for(lambda: not orphan_path.exists(), timeout_s=30)
        check = subprocess.run(
            [sys.executable, "-m", "visioniq.worker.maintenance", "--check"],
            cwd=workdir,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, check.stdout + check.stderr

        process.send_signal(signal.SIGTERM)
        assert process.wait(30) == 0
    finally:
        if process.poll() is None:
            process.kill()
        stderr = process.stderr.read() if process.stderr else ""
        if process.stderr:
            process.stderr.close()

    job = world.job(stale)
    assert job is not None
    assert (job.status, job.error_code) == ("failed", "worker_lost")
    recorded = read_heartbeat(heartbeat)[0]
    assert recorded is not None
    assert recorded.state is NotifierState.STOPPED, stderr[-2000:]
    after = subprocess.run(
        [sys.executable, "-m", "visioniq.worker.maintenance", "--check"],
        cwd=workdir,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert after.returncode == 1  # stopped: unhealthy


def test_once_runs_each_pass_one_time_and_reports_failure(tmp_path: Path) -> None:
    """Cloud scheduled job (``--once``): one reaper pass and one clean-up pass, no loop."""
    heartbeat = HeartbeatWriter(tmp_path / "heartbeat.json")
    heartbeat.start()
    calls: list[str] = []
    assert Maintenance(
        reap_once=lambda: calls.append("reap"),
        cleanup_once=lambda: calls.append("cleanup"),
        heartbeat=heartbeat,
    ).once()
    assert calls == ["reap", "cleanup"]

    def broken() -> None:
        raise OSError(5, "io")

    assert not Maintenance(
        reap_once=broken, cleanup_once=lambda: calls.append("cleanup"), heartbeat=heartbeat
    ).once()
    assert calls[-1] == "cleanup"  # a failed reaper pass never skips the clean-up
    current = heartbeat.current
    assert current is not None and current.consecutive_failures == 1


def test_the_process_once_reaps_cleans_up_and_exits(world: World, tmp_path: Path) -> None:
    stale = world.insert_job()
    world.sql(
        "UPDATE analysis_jobs SET status = 'running', claim_token = gen_random_uuid(), "
        "started_at = now() - interval '5 minutes', heartbeat_at = now() - interval '5 minutes', "
        "deadline_at = now() + interval '5 minutes' WHERE id = :j",
        j=stale,
    )
    orphan = media_original_key(world.workspace_id, uuid.uuid4(), "png")
    world.storage.write(orphan, [b"orphan"], max_bytes=10)
    orphan_path = world.root.joinpath(*orphan.parts)
    two_hours_ago = time.time() - 2 * 3600
    os.utime(orphan_path, (two_hours_ago, two_hours_ago))
    workdir = tmp_path / "workdir"  # no .env here
    workdir.mkdir()
    environment = {
        "PGOPTIONS": os.environ.get("PGOPTIONS", ""),
        "PATH": os.environ["PATH"],
        "VISIONIQ_DATABASE_URL": TEST_DATABASE_URL,
        "VISIONIQ_REDIS_URL": TEST_REDIS_URL,
        "VISIONIQ_MEDIA_ROOT": str(world.root),
        "VISIONIQ_MEDIA_MIN_FREE_BYTES": str(64 * 1024 * 1024),
        "VISIONIQ_MAINTENANCE_HEARTBEAT_FILE": str(tmp_path / "heartbeat.json"),
        "VISIONIQ_LOG_FORMAT": "json",
    }
    from sqlalchemy.engine import make_url

    assert (make_url(environment["VISIONIQ_DATABASE_URL"]).database or "").endswith("_test")
    done = subprocess.run(
        [sys.executable, "-m", "visioniq.worker.maintenance", "--once"],
        cwd=workdir,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    job = world.job(stale)
    assert job is not None
    assert (job.status, job.error_code) == ("failed", "worker_lost")
    assert not orphan_path.exists()
