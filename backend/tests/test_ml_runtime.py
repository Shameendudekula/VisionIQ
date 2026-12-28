"""The consolidated ML runtime (``visioniq.worker.combined``), quiet broker mode, worker status
intervals and on-demand capability snapshots.

Pins: the three ML processes stay separate processes with their original queues and concurrency;
a crashed one is restarted with back-off; SIGTERM is forwarded (warm shutdown) and stragglers are
killed after the grace period; the wake request is renewed only while there is work, and never
beyond the busy limit; quiet mode changes only broker chatter, never the reliability settings;
local defaults are unchanged.
"""

import json
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from redis import Redis as SyncRedis
from redis.asyncio import Redis

from tests.conftest import TEST_REDIS_URL, make_settings
from visioniq.modules.model_catalog.status import (
    DEFAULT_MAX_AGE_S,
    SNAPSHOT_PREFIX,
    ModelReport,
    WorkerReport,
    read_reports,
    report_key,
    report_options,
    report_ttl_s,
    snapshot_of,
)
from visioniq.worker import app as worker_app
from visioniq.worker import combined
from visioniq.worker import wake as wake_module
from visioniq.worker.combined import Supervisor, WakeKeeper, commands
from visioniq.worker.wake import activity_age_s, request_wake_async, touch_activity, wake_pending

# ── process layout ─────────────────────────────────────────────


def test_the_runtime_keeps_three_separate_processes_with_their_queues(tmp_path: Path) -> None:
    argv = commands(make_settings(tmp_path))
    assert set(argv) == {"jobs", "frame", "channel", "maintenance"}
    jobs, frame = " ".join(argv["jobs"]), " ".join(argv["frame"])
    assert "-Q default,long -c 1" in jobs
    assert "-Q live -c 1" in frame
    assert argv["channel"][-2:] == ["-m", "visioniq.worker.channel"]
    assert argv["maintenance"][-2:] == ["-m", "visioniq.worker.maintenance"]
    for line in (jobs, frame):  # quiet flags only in quiet mode
        assert "--without-heartbeat" not in line
    quiet = commands(make_settings(tmp_path, celery_quiet=True))
    for name in ("jobs", "frame"):
        assert quiet[name][-3:] == list(worker_app.QUIET_WORKER_ARGS)
    assert "--without" not in " ".join(quiet["channel"] + quiet["maintenance"])


def _sleeper(seconds: float = 60, *, ignore_term: bool = False) -> list[str]:
    code = "import signal,time\n"
    if ignore_term:
        code += "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    code += f"time.sleep({seconds})\n"
    return [sys.executable, "-c", code]


@pytest.fixture
def supervisor() -> Iterator[Supervisor]:
    current = Supervisor(
        {"a": _sleeper(), "b": _sleeper()},
        grace_s=5,
        spawn=lambda argv: subprocess.Popen(argv),
    )
    try:
        yield current
    finally:
        for child in current.children.values():
            if child.running():
                assert child.process is not None
                child.process.kill()
                child.process.wait()


def test_a_crashed_process_is_restarted_with_back_off(
    supervisor: Supervisor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(combined, "BACKOFF_MIN_S", 0.2)
    supervisor.start()
    assert supervisor.all_running()
    victim = supervisor.children["a"]
    assert victim.process is not None
    first_pid = victim.process.pid
    victim.process.kill()
    victim.process.wait()
    supervisor.tend()  # notices the exit and schedules a restart
    assert not victim.running() and victim.failures == 1
    assert supervisor.children["b"].running()  # the other process is unaffected
    time.sleep(0.3)
    supervisor.tend()
    assert victim.running() and victim.restarts == 1
    assert victim.process is not None and victim.process.pid != first_pid
    victim.process.kill()
    victim.process.wait()
    supervisor.tend()
    assert victim.restart_at - supervisor.clock() > 0.2  # the second delay is longer


def test_sigterm_is_forwarded_and_stragglers_are_killed(monkeypatch: pytest.MonkeyPatch) -> None:
    current = Supervisor(
        {"polite": _sleeper(), "stubborn": _sleeper(ignore_term=True)},
        grace_s=1.5,
        spawn=lambda argv: subprocess.Popen(argv),
    )
    current.start()
    time.sleep(0.5)  # let the stubborn child install its handler
    started = time.monotonic()
    current.stop()
    assert time.monotonic() - started < 5
    polite, stubborn = current.children["polite"].process, current.children["stubborn"].process
    assert polite is not None and stubborn is not None
    assert polite.returncode == -signal.SIGTERM
    assert stubborn.returncode == -signal.SIGKILL
    current.tend()  # never restarts while stopping
    assert not current.all_running()


def test_the_health_check_reads_the_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(combined, "HEARTBEAT_FILE", tmp_path / "beat")
    assert combined.check() == 1
    (tmp_path / "beat").write_text(json.dumps({"at": time.time(), "all_running": True}))
    assert combined.check() == 0
    (tmp_path / "beat").write_text(json.dumps({"at": time.time(), "all_running": False}))
    assert combined.check() == 1
    (tmp_path / "beat").write_text(json.dumps({"at": time.time() - 600, "all_running": True}))
    assert combined.check() == 1
    assert "heartbeat stale" in capsys.readouterr().out


# ── wake requests ──────────────────────────────────────────────


@pytest.fixture
def sync_redis(redis_namespace: str) -> Iterator[SyncRedis]:
    client = SyncRedis.from_url(TEST_REDIS_URL)
    try:
        yield client
    finally:
        keys = list(client.scan_iter(match=f"{redis_namespace}*"))
        if keys:
            client.delete(*keys)
        client.close()


def _keeper(
    redis: SyncRedis, namespace: str, activity: Path, *, max_busy_s: float = 3600
) -> WakeKeeper:
    return WakeKeeper(
        redis,
        namespace + ":wake",
        120,
        activity,
        max_busy_s,
        queues=(namespace + ":default", namespace + ":long", namespace + ":live"),
        unacked_key=namespace + ":unacked",
    )


def test_the_wake_request_is_renewed_only_while_there_is_work(
    sync_redis: SyncRedis, redis_namespace: str, tmp_path: Path
) -> None:
    keeper = _keeper(sync_redis, redis_namespace, tmp_path / "activity")
    assert keeper.check() is False  # idle: nothing renewed, the request lapses on its own
    assert not sync_redis.exists(keeper.key)
    sync_redis.rpush(redis_namespace + ":long", "message")
    assert keeper.check() is True
    assert sync_redis.llen(keeper.key) == 1 and 0 < sync_redis.ttl(keeper.key) <= 120
    sync_redis.delete(redis_namespace + ":long", keeper.key)
    sync_redis.hset(redis_namespace + ":unacked", "tag", "running job")
    assert keeper.check() is True  # an unacknowledged (running) job counts
    sync_redis.delete(redis_namespace + ":unacked", keeper.key)
    touch_activity(tmp_path / "activity")
    assert keeper.check() is True  # recent local activity (camera frames) counts
    assert sync_redis.llen(keeper.key) == 1


def test_the_wake_request_is_never_renewed_beyond_the_busy_limit(
    sync_redis: SyncRedis, redis_namespace: str, tmp_path: Path
) -> None:
    now = [0.0]
    keeper = _keeper(sync_redis, redis_namespace, tmp_path / "activity", max_busy_s=600)
    keeper.clock = lambda: now[0]
    sync_redis.rpush(redis_namespace + ":default", "poison")
    assert keeper.check() is True
    now[0] = 601
    sync_redis.delete(keeper.key)
    assert keeper.check() is False
    assert not sync_redis.exists(keeper.key)
    sync_redis.delete(redis_namespace + ":default")
    assert keeper.check() is False  # idle resets the busy clock
    assert keeper.busy_since is None


async def test_api_wake_requests_are_throttled(redis_client: Redis, redis_namespace: str) -> None:
    key = redis_namespace + ":wake"
    assert await request_wake_async(redis_client, key, 90) is True
    assert await request_wake_async(redis_client, key, 90) is False  # within 15 s: no writes
    assert await redis_client.llen(key) == 1
    assert 0 < await redis_client.ttl(key) <= 90
    assert await wake_pending(redis_client, key)
    await redis_client.delete(key + wake_module.THROTTLE_SUFFIX)


def test_activity_is_recorded_locally_and_throttled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "activity"
    assert activity_age_s(path) == float("inf")
    monkeypatch.setattr(wake_module, "_last_touch", 0.0)
    touch_activity(path)
    assert activity_age_s(path) < 2
    stamp = path.stat().st_mtime_ns
    touch_activity(path)  # within the throttle: no write
    assert path.stat().st_mtime_ns == stamp


# ── quiet broker mode ──────────────────────────────────────────

RELIABILITY = (
    "task_acks_late",
    "task_reject_on_worker_lost",
    "worker_prefetch_multiplier",
    "task_serializer",
    "accept_content",
    "task_annotations",
    "worker_max_tasks_per_child",
)


def test_quiet_mode_changes_only_broker_chatter(tmp_path: Path) -> None:
    normal = worker_app.create_celery_app(make_settings(tmp_path))
    quiet = worker_app.create_celery_app(make_settings(tmp_path, celery_quiet=True))
    for name in RELIABILITY:
        assert quiet.conf[name] == normal.conf[name], name
    assert normal.conf.broker_transport_options == {
        "visibility_timeout": worker_app.VISIBILITY_TIMEOUT_S
    }
    options = quiet.conf.broker_transport_options
    assert options["visibility_timeout"] == worker_app.VISIBILITY_TIMEOUT_S
    assert options["polling_interval"] == worker_app.QUIET_POLL_S
    assert quiet.conf.worker_enable_remote_control is False
    assert quiet.conf.worker_send_task_events is False
    assert normal.conf.worker_enable_remote_control is True  # the Compose health check needs it


# ── status reports and snapshots ───────────────────────────────


def test_report_lifetime_follows_the_interval(tmp_path: Path) -> None:
    assert report_ttl_s(8) == DEFAULT_MAX_AGE_S  # the historical 30 s locally
    assert report_ttl_s(30) == 90
    options = report_options(make_settings(tmp_path, worker_report_interval_s=40))
    assert options == {"max_age_s": 120, "on_demand": False}


def _worker(name: str, role: str = "jobs", **model: object) -> WorkerReport:
    return WorkerReport(
        version=1,
        worker_id=name,
        role=role,
        device="cpu",
        started_at=time.time() - 5,
        reported_at=time.time(),
        models={"m": ModelReport(weights="verified", **model)},  # type: ignore[arg-type]
        sessions=3,
    )


def test_a_snapshot_keeps_capabilities_only() -> None:
    busy = _worker("host:1:jobs", loaded=True, load_ms=850.0)
    idle = _worker("other:2:jobs")
    assert snapshot_of(busy) == snapshot_of(idle)  # load state and identity are not kept
    stored = WorkerReport.model_validate_json(snapshot_of(busy))
    assert stored.worker_id == "on-demand:jobs" and stored.sessions == 0
    assert stored.models["m"].loaded is False and stored.models["m"].weights == "verified"


async def test_snapshots_stand_in_only_for_roles_with_no_live_worker(
    redis_client: Redis,
) -> None:
    jobs_snapshot = snapshot_of(_worker("gone:1:jobs"))
    live_snapshot = snapshot_of(_worker("gone:2:live", role="live"))
    live = _worker("running:3:live", role="live")
    await redis_client.set(SNAPSHOT_PREFIX + "jobs", jobs_snapshot)
    await redis_client.set(SNAPSHOT_PREFIX + "live", live_snapshot)
    await redis_client.set(report_key(live.worker_id), live.model_dump_json(), ex=30)
    try:
        assert [r.worker_id for r in await read_reports(redis_client)] == [live.worker_id]
        found = await read_reports(redis_client, on_demand=True)
        assert sorted(r.worker_id for r in found) == ["on-demand:jobs", live.worker_id]
    finally:
        await redis_client.delete(
            SNAPSHOT_PREFIX + "jobs", SNAPSHOT_PREFIX + "live", report_key(live.worker_id)
        )


async def test_longer_intervals_keep_reports_fresh_for_three_intervals(
    redis_client: Redis,
) -> None:
    report = _worker("slow:1:jobs")
    report.reported_at = time.time() - 60
    await redis_client.set(report_key(report.worker_id), report.model_dump_json(), ex=120)
    try:
        assert await read_reports(redis_client) == []  # older than the default 30 s
        assert len(await read_reports(redis_client, max_age_s=90)) == 1
    finally:
        await redis_client.delete(report_key(report.worker_id))
