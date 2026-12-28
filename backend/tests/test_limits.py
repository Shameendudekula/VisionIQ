"""Deployment safeguards (visioniq.core.limits; docs/cloud-deployment.md#safeguards).

All are off by default (the local stack is unchanged, pinned first). Then each is switched on
against the real app (visioniq_test, Redis database 15): the pause switch, the deployment-wide
queue capacity and monthly job allowance, the per-client request limit, the per-frame HTTP live
switch, and the live-camera capacity and monthly allowances over the socket.
"""

import asyncio
import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from redis import Redis as SyncRedis
from redis.asyncio import Redis
from starlette.types import Message, Receive, Scope, Send

from tests.analysis_api_support import Factory, error, submit
from tests.analysis_api_support import analysis_app_factory as analysis_app_factory  # noqa: F401
from tests.auth_support import csrf_headers, sql
from tests.conftest import TEST_REDIS_URL, make_settings
from tests.live_support import RunningWorker, jpeg_frame, running_live_worker
from tests.test_live import LiveApp, _start, live_app, live_overrides  # noqa: F401
from visioniq.core import limits
from visioniq.core.limits import ClientRateLimitMiddleware, charge_live, check_job_capacity
from visioniq.core.security.client_address import EdgeProxy, TrustedProxies
from visioniq.modules.live import protocol
from visioniq.modules.live.session import CloseCode
from visioniq.worker import dispatch

pytestmark = pytest.mark.integration

EDGE_SECRET = "e" * 40


# ── defaults ──────────────────────────────────────────────────


def test_every_safeguard_is_off_by_default(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    assert settings.inference_paused is False
    assert settings.max_active_jobs_total is None
    assert settings.monthly_job_budget is None
    assert settings.live_monthly_budget_s is None
    assert settings.live_user_monthly_budget_s is None
    assert settings.live_max_sessions_total is None
    assert settings.live_http_enabled is True
    assert settings.api_requests_per_minute is None
    assert settings.ml_monthly_runtime_budget_s is None


@pytest.mark.parametrize(
    "bad",
    [
        {"max_active_jobs_total": 0},
        {"monthly_job_budget": 0},
        {"live_monthly_budget_s": 10},
        {"live_max_sessions_total": 0},
        {"api_requests_per_minute": 1},
        {"ml_monthly_runtime_budget_s": 60},
    ],
)
def test_safeguards_cannot_be_set_to_nonsense(tmp_path: Path, bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        make_settings(tmp_path, **bad)


# ── jobs ──────────────────────────────────────────────────────


async def test_paused_inference_refuses_jobs_and_queues_nothing(
    analysis_app_factory: Factory,  # noqa: F811
) -> None:
    async with analysis_app_factory(inference_paused=True) as running:
        response = await submit(running.alice)
        assert response.status_code == 503
        assert error(response)["code"] == "inference_paused"
        assert "paused" in error(response)["message"]
        assert running.queue.sent == []
        # Saved work stays reachable while paused.
        assert (await running.alice.client.get("/api/v1/analyses")).status_code == 200
        image = await running.alice.client.post(
            f"/api/v1/media/images/{running.alice.media_id}/analyze",
            json={"task": "detection", "model_name": "fasterrcnn-resnet50-fpn-v2"},
            headers=csrf_headers(running.alice.client),
        )
        assert image.status_code == 503
        assert error(image)["code"] == "inference_paused"
    assert sql("SELECT count(*) FROM analysis_jobs") == [(0,)]


async def test_the_queue_capacity_spans_every_workspace(
    analysis_app_factory: Factory,  # noqa: F811
) -> None:
    async with analysis_app_factory(max_active_jobs_total=2) as running:
        assert (await submit(running.alice)).status_code == 202
        assert (await submit(running.bob)).status_code == 202
        refused = await submit(running.alice)  # alice's own limit (2) is not reached
        assert refused.status_code == 503
        assert error(refused) == {
            "code": "queue_full",
            "message": "The analysis queue is full right now. Please try again in a few minutes.",
            "details": None,
        }
        assert refused.headers["retry-after"] == "120"
        assert len(running.queue.sent) == 2


async def test_concurrent_submissions_never_overshoot_the_queue_capacity(
    analysis_app_factory: Factory,  # noqa: F811
) -> None:
    async with analysis_app_factory(max_active_jobs_total=3) as running:
        responses = await asyncio.gather(*(submit(m) for m in [running.alice, running.bob] * 4))
    statuses = sorted(r.status_code for r in responses)
    # Exactly three are accepted; the others meet this cap (503) or the per-workspace one (429).
    assert statuses[:3] == [202] * 3
    assert set(statuses[3:]) <= {429, 503}
    assert 503 in statuses
    assert sql("SELECT count(*) FROM analysis_jobs") == [(3,)]


async def test_the_monthly_allowance_counts_finished_jobs_too(
    analysis_app_factory: Factory,  # noqa: F811
) -> None:
    async with analysis_app_factory(monthly_job_budget=2) as running:
        first = await submit(running.alice)
        client = running.alice.client
        cancelled = await client.post(
            f"/api/v1/analyses/{first.json()['id']}/cancel", headers=csrf_headers(client)
        )
        assert cancelled.status_code == 202
        assert (await submit(running.bob)).status_code == 202
        refused = await submit(running.alice)
        assert refused.status_code == 429
        assert error(refused)["code"] == "monthly_allowance_used"
        assert "resets on the first day of next month" in error(refused)["message"]


async def test_the_monthly_allowance_resets_with_the_month(
    analysis_app_factory: Factory,  # noqa: F811
    tmp_path: Path,
) -> None:
    async with analysis_app_factory() as running:
        for member in (running.alice, running.bob):
            assert (await submit(member)).status_code == 202
        settings = make_settings(tmp_path, monthly_job_budget=2)
        factory = running.app.state.resources.session_factory
        async with factory() as session:
            with pytest.raises(limits.MonthlyAllowanceError):
                await check_job_capacity(session, settings)
        async with factory() as session:
            next_month = datetime(2099, 1, 1, tzinfo=UTC)
            await check_job_capacity(session, settings, now=next_month)  # none created then


def test_month_boundaries_are_utc() -> None:
    late = datetime.fromisoformat("2027-01-31T23:30:00-05:00")  # already February in UTC
    assert limits.month_key(late) == "2027-02"
    assert limits.month_start(late) == datetime(2027, 2, 1, tzinfo=UTC)


# ── the inference runtime and the relay while paused ──────────


@pytest.mark.parametrize(
    "live_overrides", [{"inference_paused": True, "ml_on_demand": True}], indirect=False
)
async def test_paused_inference_never_wakes_the_runtime(
    live_app: LiveApp,  # noqa: F811
) -> None:
    await live_app.sign_in()
    client = live_app.client
    redis = SyncRedis.from_url(TEST_REDIS_URL)
    key = live_app.settings.ml_wake_key
    redis.delete(key, key + ":recent")
    try:
        state = await client.get("/api/v1/runtime")
        assert state.status_code == 200
        assert state.json()["paused"] is True
        woken = await client.post("/api/v1/runtime/wake", headers=csrf_headers(client))
        assert woken.status_code == 200
        assert woken.json()["paused"] is True
        assert redis.exists(key) == 0
    finally:
        redis.delete(key, key + ":recent")
        redis.close()


def test_the_relay_does_not_wake_the_runtime_while_paused(tmp_path: Path) -> None:
    from visioniq.core.config import WorkerSettings

    base = make_settings(tmp_path, ml_on_demand=True, inference_paused=True)
    cfg = WorkerSettings.model_validate(base.model_dump())
    wake = dispatch.waker(cfg)
    wake(3)  # no Redis client was even created: nothing to send
    assert wake.__name__ == "<lambda>"


# ── the runtime's monthly time ────────────────────────────────


def _runtime_key() -> str:
    return limits.runtime_usage_key(datetime.now(UTC))


@pytest.fixture
def runtime_usage() -> Any:
    redis = SyncRedis.from_url(TEST_REDIS_URL)
    redis.delete(_runtime_key())
    yield redis
    redis.delete(_runtime_key())
    redis.close()


async def test_a_used_runtime_allowance_refuses_jobs_and_queues_nothing(
    analysis_app_factory: Factory,  # noqa: F811
    runtime_usage: SyncRedis,
) -> None:
    runtime_usage.set(_runtime_key(), 600)
    async with analysis_app_factory(ml_monthly_runtime_budget_s=600) as running:
        refused = await submit(running.alice)
        assert refused.status_code == 429
        assert error(refused) == {
            "code": "runtime_allowance_used",
            "message": limits.RUNTIME_ALLOWANCE_MESSAGE,
            "details": None,
        }
        image = await running.alice.client.post(
            f"/api/v1/media/images/{running.alice.media_id}/analyze",
            json={"task": "detection", "model_name": "fasterrcnn-resnet50-fpn-v2"},
            headers=csrf_headers(running.alice.client),
        )
        assert image.status_code == 429
        assert error(image)["code"] == "runtime_allowance_used"
        assert running.queue.sent == []
        runtime_usage.set(_runtime_key(), 599)  # time left: accepted again
        assert (await submit(running.alice)).status_code == 202
    assert sql("SELECT count(*) FROM analysis_jobs") == [(1,)]


async def test_the_runtime_allowance_fails_closed_without_redis(tmp_path: Path) -> None:
    from redis.exceptions import ConnectionError as RedisConnectionError

    class Down:
        async def get(self, _key: str) -> None:
            raise RedisConnectionError

    with pytest.raises(limits.ServiceUnavailableError):
        await limits.check_runtime_allowance(
            Down(), make_settings(tmp_path, ml_monthly_runtime_budget_s=600)
        )
    await limits.check_runtime_allowance(Down(), make_settings(tmp_path))  # no budget: no call


@pytest.mark.parametrize(
    "live_overrides", [{"ml_monthly_runtime_budget_s": 600, "ml_on_demand": True}]
)
async def test_a_used_runtime_allowance_never_wakes_the_runtime(
    live_app: LiveApp,  # noqa: F811
    runtime_usage: SyncRedis,
) -> None:
    await live_app.sign_in()
    client = live_app.client
    key = live_app.settings.ml_wake_key
    runtime_usage.delete(key, key + ":recent")
    runtime_usage.set(_runtime_key(), 600)
    try:
        woken = await client.post("/api/v1/runtime/wake", headers=csrf_headers(client))
        assert woken.status_code == 200
        assert woken.json()["allowance_used"] is True
        assert runtime_usage.exists(key) == 0
        runtime_usage.set(_runtime_key(), 10)
        woken = await client.post("/api/v1/runtime/wake", headers=csrf_headers(client))
        assert woken.json()["allowance_used"] is False
        assert runtime_usage.exists(key) == 1
    finally:
        runtime_usage.delete(key, key + ":recent")


def test_the_relay_does_not_wake_the_runtime_once_its_time_is_used(
    tmp_path: Path, runtime_usage: SyncRedis
) -> None:
    from visioniq.core.config import WorkerSettings

    base = make_settings(tmp_path, ml_on_demand=True, ml_monthly_runtime_budget_s=600)
    cfg = WorkerSettings.model_validate(base.model_dump())
    runtime_usage.delete(cfg.ml_wake_key)
    runtime_usage.set(_runtime_key(), 600)
    wake = dispatch.waker(cfg)
    try:
        wake(1)
        assert runtime_usage.exists(cfg.ml_wake_key) == 0
        runtime_usage.set(_runtime_key(), 0)
        wake(1)
        assert runtime_usage.exists(cfg.ml_wake_key) == 1
    finally:
        runtime_usage.delete(cfg.ml_wake_key)


def test_the_runtime_meters_its_uptime_and_lets_itself_scale_in(
    tmp_path: Path, runtime_usage: SyncRedis
) -> None:
    from visioniq.worker.combined import WakeKeeper

    activity = tmp_path / "activity"
    activity.touch()  # busy throughout: only the allowance can stop the renewals
    now = [0.0]
    settings = make_settings(tmp_path, ml_monthly_runtime_budget_s=600)
    wake_key = "visioniq:test:wake"
    keeper = WakeKeeper(
        runtime_usage, wake_key, 10**6, activity, 10**6, clock=lambda: now[0], settings=settings
    )
    try:
        assert keeper.check() is True  # first check: nothing elapsed yet
        assert int(runtime_usage.get(_runtime_key()) or 0) == 0
        now[0] = 500.0
        assert keeper.check() is True
        assert int(runtime_usage.get(_runtime_key())) == 500
        assert 0 < runtime_usage.ttl(_runtime_key()) <= 40 * 86_400
        runtime_usage.delete(wake_key)
        now[0] = 560.0
        assert keeper.check() is True  # 560 of 600
        runtime_usage.delete(wake_key)
        now[0] = 620.0
        assert keeper.check() is False  # used: the wake request is not renewed
        assert runtime_usage.exists(wake_key) == 0
        assert int(runtime_usage.get(_runtime_key())) == 620
    finally:
        runtime_usage.delete(wake_key)


def test_no_budget_means_no_metering(tmp_path: Path, runtime_usage: SyncRedis) -> None:
    from visioniq.worker.combined import WakeKeeper

    keeper = WakeKeeper(
        runtime_usage,
        "visioniq:test:wake",
        60,
        tmp_path / "none",
        60,
        settings=make_settings(tmp_path),
    )
    assert keeper.meter() is True
    assert runtime_usage.exists(_runtime_key()) == 0


# ── the per-frame HTTP live endpoint ──────────────────────────


def _jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (90, 120, 150)).save(buffer, "JPEG")
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("live_overrides", "status", "code"),
    [
        ({"live_http_enabled": False}, 409, "live_transport"),
        ({"inference_paused": True}, 503, "inference_paused"),
    ],
)
async def test_the_http_live_endpoint_can_be_switched_off(
    live_app: LiveApp,  # noqa: F811
    status: int,
    code: str,
) -> None:
    await live_app.sign_in()
    client = live_app.client
    response = await client.post(
        "/api/v1/live?threshold=0.5",
        files={"file": ("frame.jpg", _jpeg(), "image/jpeg")},
        headers=csrf_headers(client),
    )
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


# ── live sessions ─────────────────────────────────────────────


@pytest.fixture
def worker(live_app: LiveApp) -> Any:  # noqa: F811
    with running_live_worker(live_app.settings) as running:
        yield running


def _usage(live: LiveApp, suffix: str = "") -> str:
    return limits.LIVE_USAGE_PREFIX + limits.month_key(datetime.now(UTC)) + suffix


@pytest.fixture
def usage_keys(live_app: LiveApp) -> Any:  # noqa: F811
    redis = SyncRedis.from_url(TEST_REDIS_URL)
    yield redis
    keys = list(redis.scan_iter(match=limits.LIVE_USAGE_PREFIX + "*", count=500))
    if keys:
        redis.delete(*keys)
    redis.delete(limits.LIVE_ALL_SESSIONS_KEY)
    redis.close()


@pytest.mark.parametrize("live_overrides", [{"inference_paused": True}])
async def test_paused_inference_refuses_live_sessions(
    live_app: LiveApp,  # noqa: F811
    worker: RunningWorker,
) -> None:
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_start(live_app))
    error_message = await ws.until("error")
    assert error_message["code"] == "inference_paused"
    assert await ws.closed() == CloseCode.UNAVAILABLE
    assert worker.engine.session_count == 0


@pytest.mark.parametrize("live_overrides", [{"ml_monthly_runtime_budget_s": 600}])
async def test_a_used_runtime_allowance_refuses_live_sessions(
    live_app: LiveApp,  # noqa: F811
    worker: RunningWorker,
    runtime_usage: SyncRedis,
) -> None:
    runtime_usage.set(_runtime_key(), 600)
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_start(live_app))
    refused = await ws.until("error")
    assert refused["code"] == "runtime_allowance_used"
    assert refused["message"] == limits.RUNTIME_ALLOWANCE_MESSAGE
    assert await ws.closed() == CloseCode.TIME_LIMIT
    assert worker.engine.session_count == 0


@pytest.mark.parametrize("live_overrides", [{"live_max_sessions_total": 1}])
async def test_live_capacity_spans_every_user(
    live_app: LiveApp,  # noqa: F811
    worker: RunningWorker,
    usage_keys: SyncRedis,
) -> None:
    first = live_app.socket(await live_app.sign_in("first@example.com"))
    await first.connect()
    await first.send_json(_start(live_app))
    await first.until("ready")
    second = live_app.socket(await live_app.sign_in("second@example.com"))
    await second.connect()
    await second.send_json(_start(live_app))
    refused = await second.until("error")
    assert refused["code"] == "live_capacity"
    assert "capacity" in refused["message"]
    assert await second.closed() == CloseCode.SESSION_LIMIT
    # The refused session released its own per-user slot.
    assert usage_keys.zcard(protocol.users_key(live_app.user_ids[1])) == 0
    await first.send_json({"type": "stop"})
    assert await first.closed() == CloseCode.NORMAL
    assert usage_keys.zcard(limits.LIVE_ALL_SESSIONS_KEY) == 0
    third = live_app.socket(live_app.headers())
    await third.connect()
    await third.send_json(_start(live_app))
    await third.until("ready")  # the slot is free again
    await third.send_json({"type": "stop"})
    assert await third.closed() == CloseCode.NORMAL


@pytest.mark.parametrize(
    ("live_overrides", "suffix", "code"),
    [
        ({"live_monthly_budget_s": 600}, "", "live_allowance_used"),
        ({"live_user_monthly_budget_s": 600}, "user", "live_user_allowance_used"),
    ],
)
async def test_a_used_live_allowance_refuses_new_sessions(
    live_app: LiveApp,  # noqa: F811
    worker: RunningWorker,
    usage_keys: SyncRedis,
    suffix: str,
    code: str,
) -> None:
    headers = await live_app.sign_in()
    key = _usage(live_app, ":" + str(live_app.user_ids[0]) if suffix else "")
    usage_keys.set(key, 600)
    ws = live_app.socket(headers)
    await ws.connect()
    await ws.send_json(_start(live_app))
    refused = await ws.until("error")
    assert refused["code"] == code
    assert "resets on the first day of next month" in refused["message"]
    assert await ws.closed() == CloseCode.TIME_LIMIT
    assert worker.engine.session_count == 0


@pytest.mark.parametrize("live_overrides", [{"live_user_monthly_budget_s": 120}])
async def test_live_time_is_charged_while_streaming_and_ends_the_session(
    live_app: LiveApp,  # noqa: F811
    worker: RunningWorker,
    usage_keys: SyncRedis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from visioniq.modules.live import session as live_session

    clock = [1000.0]
    # The session's own clock only (never the event loop's), and no idle limit to race with.
    kwdefaults = live_session.LiveConnection.__init__.__kwdefaults__
    assert kwdefaults is not None
    monkeypatch.setitem(kwdefaults, "clock", lambda: clock[0])
    monkeypatch.setattr(live_session, "IDLE_LIMIT_S", 10_000.0)
    headers = await live_app.sign_in()
    mine = _usage(live_app, ":" + str(live_app.user_ids[0]))
    ws = live_app.socket(headers)
    await ws.connect()
    await ws.send_json(_start(live_app))
    await ws.until("ready")
    await ws.send_bytes(protocol.client_frame(1, jpeg_frame()))
    await ws.until("result")
    clock[0] += 61  # past one charge interval
    await ws.send_bytes(protocol.client_frame(2, jpeg_frame()))
    await ws.until("result")
    assert int(usage_keys.get(mine) or 0) == 61
    clock[0] += 61  # 122 s in total: over the 120 s allowance
    await ws.send_bytes(protocol.client_frame(3, jpeg_frame()))
    ended = await ws.until("error")
    assert ended["code"] == "live_user_allowance_used"
    assert await ws.closed() == CloseCode.TIME_LIMIT
    assert int(usage_keys.get(mine) or 0) >= 122
    assert 0 < usage_keys.ttl(mine) <= 40 * 24 * 3600


async def test_charging_costs_nothing_without_an_allowance(redis_client: Redis) -> None:
    settings = make_settings(Path("unused"))

    class NoRedis:
        async def eval(self, *args: Any) -> Any:
            raise AssertionError("no Redis command without an allowance")

    assert await charge_live(NoRedis(), settings, "user", 30) is None


async def test_charging_reports_which_allowance_is_used(redis_client: Redis) -> None:
    settings = make_settings(
        Path("unused"), live_monthly_budget_s=100, live_user_monthly_budget_s=60
    )
    now = datetime(2031, 5, 4, tzinfo=UTC)
    keys = limits.live_usage_keys("u1", now)
    try:
        assert await charge_live(redis_client, settings, "u1", 59, now=now) is None
        assert await charge_live(redis_client, settings, "u1", 1, now=now) == (
            limits.LIVE_USER_ALLOWANCE_USED
        )
        assert await charge_live(redis_client, settings, "u2", 40, now=now) == (
            limits.LIVE_ALLOWANCE_USED
        )
        assert int(await redis_client.get(keys[0])) == 100
    finally:
        await redis_client.delete(*keys, limits.live_usage_keys("u2", now)[1])


# ── the per-client request limit ──────────────────────────────


async def _call(app: Any, path: str, headers: dict[str, str]) -> Message:
    scope: Scope = {
        "type": "http",
        "method": "GET",
        "path": path,
        "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
        "client": ("10.0.0.1", 1234),
        "state": {},
    }
    sent: list[Message] = []

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Message) -> None:
        sent.append(message)

    await app(scope, receive, send)
    return sent[0]


async def _ok(scope: Scope, receive: Receive, send: Send) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b""})


def _edge_headers(ip: str) -> dict[str, str]:
    return {"x-visioniq-edge": EDGE_SECRET, "x-real-ip": ip}


async def test_requests_are_limited_per_client_address() -> None:
    clock = [0.0]
    app = ClientRateLimitMiddleware(
        _ok,
        per_minute=3,
        trusted=TrustedProxies([]),
        edge=EdgeProxy(EDGE_SECRET),
        clock=lambda: clock[0],
    )
    statuses = [
        (await _call(app, "/api/v1/media", _edge_headers("203.0.113.7")))["status"]
        for _ in range(4)
    ]
    assert statuses == [200, 200, 200, 429]
    refused = await _call(app, "/api/v1/media", _edge_headers("203.0.113.7"))
    headers = dict(refused["headers"])
    assert int(headers[b"retry-after"]) >= 1
    # Another address has its own budget; health probes are never limited.
    assert (await _call(app, "/api/v1/media", _edge_headers("198.51.100.9")))["status"] == 200
    assert (await _call(app, "/api/v1/health/live", _edge_headers("203.0.113.7")))["status"] == 200
    # A request that did not come through the edge has no address here (the edge check refuses
    # it later); a spoofed X-Real-IP without the secret cannot drain someone else's budget.
    spoof = {"x-real-ip": "198.51.100.9"}
    for _ in range(10):
        assert (await _call(app, "/api/v1/media", spoof))["status"] == 200
    assert (await _call(app, "/api/v1/media", _edge_headers("198.51.100.9")))["status"] == 200
    clock[0] += 20  # one token back (3 a minute)
    assert (await _call(app, "/api/v1/media", _edge_headers("203.0.113.7")))["status"] == 200
    assert (await _call(app, "/api/v1/media", _edge_headers("203.0.113.7")))["status"] == 429


async def test_the_request_limiter_forgets_the_oldest_clients() -> None:
    app = ClientRateLimitMiddleware(
        _ok, per_minute=10, trusted=TrustedProxies([]), edge=EdgeProxy(EDGE_SECRET)
    )
    app.MAX_CLIENTS = 5  # type: ignore[misc]
    for i in range(20):
        await _call(app, "/api/v1/media", _edge_headers(f"203.0.113.{i + 1}"))
    assert len(app._buckets) == 5


@pytest.mark.parametrize(
    "live_overrides",
    [{"api_requests_per_minute": 10, "edge_proxy_secret": EDGE_SECRET}],
)
async def test_the_app_installs_the_request_limit_when_configured(
    live_app: LiveApp,  # noqa: F811
) -> None:
    client = live_app.client
    statuses = []
    for _ in range(12):
        response = await client.get("/api/v1/auth/me", headers=_edge_headers("203.0.113.50"))
        statuses.append(response.status_code)
    assert statuses[-1] == 429
    assert statuses.count(429) == 2
    assert response.json()["error"]["code"] == "rate_limited"
