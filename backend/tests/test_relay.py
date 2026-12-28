"""The event-driven job relay and wake requests (scale-to-zero, migration ``f3a1c9d2b7e4``).

Pins the outbox guarantees that NOTIFY must not weaken:

- a notification is delivered only after the job's transaction commits (never on rollback);
- the relay dispatches on a notification without waiting for its sweep, and the sweep still finds
  work when notifications are missed (listener down);
- a publish failure leaves the job queued and it is sent later; a lost commit after a successful
  publish yields a duplicate message (harmless: the runner claims once), never a lost job;
- a dispatched job whose message was lost is re-sent after 60 s; concurrent relays never send a
  job twice in one round;
- ``--once`` drains and exits; on-demand mode records an expiring, bounded wake request.
"""

import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from redis import Redis as SyncRedis
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from tests.analysis_api_support import RecordingQueue
from tests.analysis_support import World
from tests.conftest import TEST_DATABASE_URL, TEST_REDIS_URL, make_settings
from visioniq.db.notify import JOB_CHANNEL, Listener, listen_engine
from visioniq.modules.analysis.detectors import FAKE_MODEL_KEY
from visioniq.modules.analysis.queue import QueueUnavailableError
from visioniq.worker import dispatch as relay_module
from visioniq.worker.dispatch import Relay, dispatch, drain
from visioniq.worker.wake import request_wake

pytestmark = pytest.mark.integration


@pytest.fixture
def listener(tmp_path: Path) -> Iterator[Listener]:
    settings = make_settings(tmp_path / "media")
    current = Listener(listen_engine(settings, application_name="test-listen"), JOB_CHANNEL)
    assert current.wait(0.1) is True  # a new connection always reports a possible miss
    assert current.connected
    try:
        yield current
    finally:
        current.close()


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


def _dispatched_at(world: World, job_id: uuid.UUID) -> Any:
    return world.sql("SELECT dispatched_at FROM analysis_jobs WHERE id = :id", id=job_id)[0][0]


def test_a_queued_job_notifies_only_after_commit(world: World, listener: Listener) -> None:
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    with engine.connect() as connection:
        transaction = connection.begin()
        job_id = uuid.uuid4()
        connection.execute(
            text(
                "INSERT INTO analysis_jobs (id, workspace_id, media_asset_id, task, model_key, "
                "status, params) VALUES (:id, :ws, :m, 'detection', :k, 'queued', '{}')"
            ),
            {"id": job_id, "ws": world.workspace_id, "m": world.media_id, "k": FAKE_MODEL_KEY},
        )
        assert listener.wait(0.4) is False  # not before commit
        transaction.rollback()
    assert listener.wait(0.4) is False  # and never for a rolled-back job
    world.insert_job()
    assert listener.wait(5) is True


def test_dispatching_a_job_does_not_notify_again(world: World, listener: Listener) -> None:
    world.insert_job()
    assert listener.wait(5) is True
    queue = RecordingQueue()
    assert drain(world.sessions, queue) == 1
    assert listener.wait(0.4) is False  # dispatched_at is set: the trigger stays quiet


def test_the_relay_dispatches_on_notification_without_waiting_for_its_sweep(
    world: World, tmp_path: Path
) -> None:
    queue = RecordingQueue()
    stop = threading.Event()
    settings = make_settings(tmp_path / "media")
    relay = Relay(
        world.sessions,
        queue,
        sweep_s=60.0,
        listener=Listener(
            listen_engine(settings, application_name="test-relay"), JOB_CHANNEL, stopped=stop.is_set
        ),
        beat=tmp_path / "beat",
        stopped=stop.is_set,
    )
    thread = threading.Thread(target=relay.run, daemon=True)
    thread.start()
    try:
        time.sleep(0.5)  # the relay is idle and listening
        job_id = world.insert_job()
        deadline = time.monotonic() + 5
        while job_id not in queue.sent and time.monotonic() < deadline:
            time.sleep(0.05)
        assert queue.sent == [job_id]
        assert (tmp_path / "beat").exists()
    finally:
        stop.set()
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_the_sweep_finds_jobs_when_notifications_are_missed(world: World, tmp_path: Path) -> None:
    queue = RecordingQueue()
    stop = threading.Event()
    unreachable = make_settings(
        tmp_path / "media",
        database_url="postgresql+psycopg://visioniq@127.0.0.1:9/visioniq_test",
        database_connect_timeout_s=1,
    )
    relay = Relay(
        world.sessions,
        queue,
        sweep_s=0.5,
        listener=Listener(
            listen_engine(unreachable, application_name="test-relay"),
            JOB_CHANNEL,
            stopped=stop.is_set,
        ),
        beat=tmp_path / "beat",
        stopped=stop.is_set,
    )
    thread = threading.Thread(target=relay.run, daemon=True)
    thread.start()
    try:
        job_id = world.insert_job()
        deadline = time.monotonic() + 8
        while job_id not in queue.sent and time.monotonic() < deadline:
            time.sleep(0.05)
        assert queue.sent == [job_id]
    finally:
        stop.set()
        thread.join(timeout=8)


def test_a_publish_failure_keeps_the_job_queued_until_it_is_sent(world: World) -> None:
    job_id = world.insert_job()
    failing = RecordingQueue(fail=True)
    with pytest.raises(QueueUnavailableError):
        drain(world.sessions, failing)
    assert _dispatched_at(world, job_id) is None
    working = RecordingQueue()
    assert drain(world.sessions, working) == 1
    assert working.sent == [job_id]
    assert _dispatched_at(world, job_id) is not None


class LostCommitQueue(RecordingQueue):
    """The broker accepted the message, but the relay never learnt it (connection lost)."""

    def send(self, job_id: uuid.UUID) -> None:
        super().send(job_id)
        raise QueueUnavailableError("ConnectionError")


def test_a_lost_commit_after_publishing_gives_a_duplicate_never_a_loss(world: World) -> None:
    job_id = world.insert_job()
    lossy = LostCommitQueue()
    with pytest.raises(QueueUnavailableError):
        drain(world.sessions, lossy)
    assert lossy.sent == [job_id]
    assert _dispatched_at(world, job_id) is None  # rolled back: still the relay's work
    again = RecordingQueue()
    assert drain(world.sessions, again) == 1
    assert again.sent == [job_id]  # delivered twice in total; the runner claims it once


def test_a_dispatched_job_whose_message_was_lost_is_sent_again_after_a_minute(
    world: World,
) -> None:
    job_id = world.insert_job()
    queue = RecordingQueue()
    assert drain(world.sessions, queue) == 1
    assert drain(world.sessions, queue) == 0  # not again within the minute
    world.sql(
        "UPDATE analysis_jobs SET dispatched_at = now() - interval '61 seconds' WHERE id = :id",
        id=job_id,
    )
    assert drain(world.sessions, queue) == 1
    assert queue.sent == [job_id, job_id]


def test_concurrent_relays_never_send_a_job_twice_in_one_round(world: World) -> None:
    jobs = {world.insert_job() for _ in range(12)}
    queues = [RecordingQueue(delay_s=0.02) for _ in range(3)]
    threads = [threading.Thread(target=drain, args=(world.sessions, q)) for q in queues]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    sent = [job for q in queues for job in q.sent]
    assert sorted(sent) == sorted(jobs)


def test_drain_is_bounded(world: World) -> None:
    for _ in range(3):
        world.insert_job()
    queue = RecordingQueue()
    assert drain(world.sessions, queue, limit=2) == 2
    assert drain(world.sessions, queue) == 1


def _patch_main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, queue: RecordingQueue, **overrides: Any
) -> None:
    settings = make_settings(tmp_path / "media", **overrides)
    monkeypatch.setattr(relay_module, "get_worker_settings", lambda: settings)
    monkeypatch.setattr(relay_module, "CeleryJobQueue", lambda _cfg: queue)


def test_once_mode_drains_and_exits(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jobs = [world.insert_job() for _ in range(2)]
    queue = RecordingQueue()
    _patch_main(monkeypatch, tmp_path, queue)
    assert relay_module.main(["--once"]) == 0
    assert sorted(queue.sent) == sorted(jobs)


def test_on_demand_dispatch_records_an_expiring_wake_request(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sync_redis: SyncRedis,
    redis_namespace: str,
) -> None:
    key = redis_namespace + ":wake"
    queue = RecordingQueue()
    _patch_main(
        monkeypatch,
        tmp_path,
        queue,
        ml_on_demand=True,
        ml_wake_key=key,
        ml_idle_s=120,
        redis_url=TEST_REDIS_URL,
    )
    assert relay_module.main(["--once"]) == 0
    assert not sync_redis.exists(key)  # nothing dispatched: no wake request
    world.insert_job()
    assert relay_module.main(["--once"]) == 0
    assert sync_redis.llen(key) == 1
    assert 0 < sync_redis.ttl(key) <= 120


def test_wake_requests_stay_bounded(sync_redis: SyncRedis, redis_namespace: str) -> None:
    key = redis_namespace + ":wake"
    for _ in range(5):
        request_wake(sync_redis, key, 60)
    assert sync_redis.llen(key) == 1  # idempotent: the list never grows
    assert 0 < sync_redis.ttl(key) <= 60


def test_without_on_demand_the_relay_never_touches_redis(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world.insert_job()
    queue = RecordingQueue()
    _patch_main(monkeypatch, tmp_path, queue, redis_url="redis://127.0.0.1:9/0")
    assert relay_module.main(["--once"]) == 0  # an unreachable Redis is never contacted
    assert len(queue.sent) == 1


def test_dispatch_still_sends_long_tasks_to_the_long_queue(world: World) -> None:
    job_id = world.insert_job()
    world.sql("UPDATE analysis_jobs SET task = 'video' WHERE id = :id", id=job_id)
    queue = RecordingQueue()
    assert dispatch(sessionmaker(world.engine), queue) == 1
    assert queue.long_sent == [job_id] and queue.sent == []


def test_the_models_and_the_migration_install_the_same_triggers() -> None:
    import importlib.util

    from visioniq.db import notify

    path = Path(__file__).resolve().parents[1] / "migrations" / "versions"
    [migration] = path.glob("*_f3a1c9d2b7e4_dispatch_notify.py")
    spec = importlib.util.spec_from_file_location("dispatch_notify", migration)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in (
        "JOB_FUNCTION_SQL",
        "JOB_TRIGGER_SQL",
        "OUTBOX_FUNCTION_SQL",
        "OUTBOX_TRIGGER_SQL",
    ):
        assert getattr(module, name) == getattr(notify, name), name


def test_listening_uses_the_direct_url_when_one_is_set(tmp_path: Path) -> None:
    # Behind a transaction-mode pooler LISTEN never receives anything, so the cloud gives the
    # listeners a direct endpoint; everything else keeps the pooled URL.
    pooled = "postgresql+psycopg://app:pw-a8f3q@ep-x-pooler.example.org:5432/visioniq"
    direct = "postgresql+psycopg://app:pw-a8f3q@ep-x.example.org:5432/visioniq"
    settings = make_settings(tmp_path, database_url=pooled, database_listen_url=direct)
    assert listen_engine(settings, application_name="t").url.host == "ep-x.example.org"
    assert "pw-a8f3q" not in repr(settings)
    fallback = make_settings(tmp_path, database_url=pooled)
    assert listen_engine(fallback, application_name="t").url.host == "ep-x-pooler.example.org"
