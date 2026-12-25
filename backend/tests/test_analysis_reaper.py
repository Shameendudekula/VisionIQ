"""The stale-job reaper (B9; ADR-0013, decision 6b) and worker crashes, against visioniq_test.

The crash test runs a real worker process that claims a job and blocks inside a stage, kills it
with SIGKILL, and checks that the reaper records ``worker_lost`` once the heartbeat stops and
that the redelivered message then does nothing.
"""

import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

from tests.analysis_support import World, make_runner, wait_for
from tests.conftest import TEST_DATABASE_URL
from visioniq.modules.analysis.reaper import ReapReport, reap

pytestmark = pytest.mark.integration

BACKEND = Path(__file__).resolve().parents[1]
NOT_STARTED_S = 7200


def running_job(world: World, *, heartbeat_ago_s: int, status: str = "running") -> uuid.UUID:
    job_id = world.insert_job()
    world.sql(
        "UPDATE analysis_jobs SET status = :status, claim_token = gen_random_uuid(), "
        "started_at = now() - make_interval(secs => :ago), heartbeat_at = now() - "
        "make_interval(secs => :ago), deadline_at = now() + interval '10 minutes' WHERE id = :j",
        status=status,
        ago=heartbeat_ago_s,
        j=job_id,
    )
    return job_id


def state(world: World, job_id: uuid.UUID) -> tuple[str, str | None]:
    job = world.job(job_id)
    assert job is not None
    return job.status, job.error_code


def test_stale_jobs_are_reaped_and_fresh_ones_are_not(world: World) -> None:
    lost = running_job(world, heartbeat_ago_s=120)
    stopping = running_job(world, heartbeat_ago_s=120, status="cancelling")
    alive = running_job(world, heartbeat_ago_s=5)
    forgotten = world.insert_job(created_ago_s=NOT_STARTED_S + 60)
    waiting = world.insert_job(created_ago_s=60)

    report = reap(world.sessions, not_started_after_s=NOT_STARTED_S)

    assert report.worker_lost == [lost]
    assert report.cancelled == [stopping]
    assert report.not_started == [forgotten]
    assert state(world, lost) == ("failed", "worker_lost")
    assert state(world, stopping) == ("cancelled", None)
    assert state(world, forgotten) == ("failed", "not_started")
    assert state(world, alive) == ("running", None)
    assert state(world, waiting) == ("queued", None)
    for job_id in (lost, stopping, forgotten):
        job = world.job(job_id)
        assert job is not None
        assert job.finished_at is not None


def test_finished_jobs_are_never_touched(world: World) -> None:
    job_id = world.insert_job(created_ago_s=NOT_STARTED_S + 60)
    make_runner(world).run(job_id)
    world.sql(
        "UPDATE analysis_jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = :j", j=job_id
    )

    assert reap(world.sessions, not_started_after_s=NOT_STARTED_S).total == 0
    assert state(world, job_id) == ("succeeded", None)


def test_concurrent_reapers_reap_each_job_exactly_once(world: World) -> None:
    jobs = {running_job(world, heartbeat_ago_s=300) for _ in range(10)}
    reports: list[ReapReport] = []
    barrier = threading.Barrier(6)

    def run() -> None:
        barrier.wait()
        reports.append(reap(world.sessions, not_started_after_s=NOT_STARTED_S))

    threads = [threading.Thread(target=run) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    reaped = [job_id for report in reports for job_id in report.worker_lost]
    assert sorted(reaped) == sorted(jobs)  # every job once, none twice
    assert all(state(world, job_id) == ("failed", "worker_lost") for job_id in jobs)


def test_a_killed_worker_is_reaped_and_its_redelivered_message_does_nothing(world: World) -> None:
    job_id = world.insert_job()
    child = subprocess.Popen(  # noqa: S603 - this interpreter, a module of the test suite
        [
            sys.executable,
            "-m",
            "tests.support.job_worker_child",
            TEST_DATABASE_URL,
            str(world.root),
            str(job_id),
        ],
        cwd=BACKEND,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        blocked = threading.Event()

        def read_until_blocked() -> None:
            for output_line in child.stdout:  # type: ignore[union-attr]
                if output_line.strip() == "BLOCKED":  # the child's log lines come first
                    blocked.set()
                    return

        threading.Thread(target=read_until_blocked, daemon=True).start()
        assert blocked.wait(30), "the worker never reached its detector stage"
        assert state(world, job_id) == ("running", None)
        job = world.job(job_id)
        assert job is not None
        first_beat = job.heartbeat_at
        assert wait_for(
            lambda: (j := world.job(job_id)) is not None and j.heartbeat_at != first_beat
        )

        os.kill(child.pid, signal.SIGKILL)  # no clean-up of any kind runs
        child.wait(10)
    finally:
        if child.poll() is None:
            child.kill()
        child.stdout.close()  # type: ignore[union-attr]
        child.stderr.close()  # type: ignore[union-attr]

    assert state(world, job_id) == ("running", None)  # nobody recorded anything yet
    time.sleep(1.5)
    report = reap(world.sessions, not_started_after_s=NOT_STARTED_S, stale_after_s=1)

    assert report.worker_lost == [job_id]
    assert state(world, job_id) == ("failed", "worker_lost")
    assert make_runner(world).run(job_id) == "not_claimed"  # the redelivered message
    assert world.detections(job_id) == []
