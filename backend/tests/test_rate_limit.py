"""Redis rate limiter: real Redis (test database), one key namespace per test."""

import asyncio
import math
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from redis.asyncio import Redis

from tests.conftest import (
    JSON_LOGGING,
    TEST_REDIS_URL,
    UNREACHABLE_REDIS_URL,
    LogReader,
    make_settings,
    running_client,
)
from visioniq.core.config import RateLimitSpec
from visioniq.core.errors import RateLimitedError, retry_after_seconds
from visioniq.core.security.rate_limit import (
    RELEASE_SCRIPT,
    REROUTE_SCRIPT,
    RESERVE_SCRIPT,
    RateLimiterUnavailableError,
    RateLimitKey,
    RateLimitKeys,
    RateLimitRule,
    RedisRateLimiter,
)
from visioniq.main import create_app

pytestmark = pytest.mark.integration

HMAC_KEY = b"rate-limit-test-hmac-key-0123456"


def rule(name: str, limit: int, window_s: int) -> RateLimitRule:
    return RateLimitRule(name, RateLimitSpec(limit=limit, window_s=window_s))


@pytest.fixture
def keys(redis_namespace: str) -> RateLimitKeys:
    return RateLimitKeys(HMAC_KEY, prefix=f"{redis_namespace}:rl:v1")


@pytest.fixture
def limiter(redis_client: Redis) -> RedisRateLimiter:
    return RedisRateLimiter(redis_client, timeout_s=2)


async def redis_now_ms(client: Redis) -> int:
    seconds, micros = await client.time()
    return int(seconds) * 1000 + int(micros) // 1000


async def seed_saturated(
    client: Redis, key: RateLimitKey, *, wait_ms: int, now_ms: int, extra: int = 0
) -> None:
    """Fill ``key`` to its limit so that it opens exactly ``wait_ms`` after ``now_ms``."""
    spec = key.rule.spec
    oldest = now_ms - (spec.window_ms - wait_ms)
    entries = {f"seed-{i}": oldest + i for i in range(spec.limit + extra)}
    await client.zadd(key.redis_key, entries)
    await client.pexpire(key.redis_key, spec.window_ms)


async def blocked_wait(limiter: RedisRateLimiter, *paths: Sequence[RateLimitKey]) -> int:
    with pytest.raises(RateLimitedError) as error:
        await limiter.reserve(*paths)
    return error.value.retry_after_ms


async def count(client: Redis, key: RateLimitKey) -> int:
    return int(await client.zcard(key.redis_key))


# ── Basic behaviour ────────────────────────────────────────────


async def test_allows_up_to_the_limit_then_blocks_without_recording(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    key = keys.key(rule("t:email", 3, 60), "alice@example.test")
    for _ in range(3):
        await limiter.reserve([key])

    with pytest.raises(RateLimitedError):
        await limiter.reserve([key])

    assert await count(redis_client, key) == 3


async def test_every_key_has_a_ttl_no_longer_than_its_window(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis, redis_namespace: str
) -> None:
    await limiter.reserve(
        [keys.key(rule("t:a", 5, 60), "x"), keys.key(rule("t:b", 5, 900), "x", "203.0.113.9")]
    )

    names = [k async for k in redis_client.scan_iter(match=f"{redis_namespace}:*")]
    assert len(names) == 2
    for name in names:
        ttl = await redis_client.pttl(name)
        assert 0 < ttl <= 900_000


async def test_entries_expire_with_the_window(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    key = keys.key(rule("t:short", 1, 1), "x")
    await limiter.reserve([key])
    with pytest.raises(RateLimitedError):
        await limiter.reserve([key])

    await asyncio.sleep(1.05)

    await limiter.reserve([key])  # the old entry aged out
    assert await count(redis_client, key) == 1


async def test_release_removes_only_the_attempts_own_entry(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    key = keys.key(rule("t:email", 10, 60), "x")
    for _ in range(4):
        await limiter.reserve([key])  # four failed attempts (kept)
    success = await limiter.reserve([key])

    await limiter.release(success)
    await limiter.release(success)  # idempotent

    assert await count(redis_client, key) == 4


async def test_release_never_creates_a_key(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    key = keys.key(rule("t:email", 10, 60), "x")
    reservation = await limiter.reserve([key])
    await redis_client.delete(key.redis_key)  # as if the window had expired

    await limiter.release(reservation)

    assert await redis_client.exists(key.redis_key) == 0


# ── Retry-After ────────────────────────────────────────────────


async def _assert_wait(
    limiter: RedisRateLimiter,
    redis_client: Redis,
    started_ms: int,
    expected_ms: int,
    *paths: Sequence[RateLimitKey],
) -> None:
    wait = await blocked_wait(limiter, *paths)
    elapsed = await redis_now_ms(redis_client) - started_ms
    assert expected_ms - elapsed <= wait <= expected_ms
    assert retry_after_seconds(wait) == math.ceil(expected_ms / 1000)


@pytest.mark.parametrize(
    ("email_wait", "ip_wait"),
    [(120_500, 600_500), (600_500, 120_500)],
    ids=["email-opens-first", "ip-opens-first"],
)
async def test_a_path_opens_only_when_all_its_rules_allow(
    limiter: RedisRateLimiter,
    keys: RateLimitKeys,
    redis_client: Redis,
    email_wait: int,
    ip_wait: int,
) -> None:
    email = keys.key(rule("t:email", 2, 3600), "alice@example.test")
    ip = keys.key(rule("t:ip", 3, 900), "203.0.113.9")
    now = await redis_now_ms(redis_client)
    await seed_saturated(redis_client, email, wait_ms=email_wait, now_ms=now)
    await seed_saturated(redis_client, ip, wait_ms=ip_wait, now_ms=now)

    await _assert_wait(limiter, redis_client, now, 600_500, [email, ip])


async def test_wait_is_the_maximum_over_saturated_rules_only(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    saturated = [
        (keys.key(rule("t:email_ip", 5, 900), "a", "b"), 300_500),
        (keys.key(rule("t:email", 15, 3600), "a"), 1_800_500),
        (keys.key(rule("t:ip", 50, 900), "b"), 60_500),
    ]
    open_rule = keys.key(rule("t:other", 5, 3600), "a")
    now = await redis_now_ms(redis_client)
    for key, wait in saturated:
        await seed_saturated(redis_client, key, wait_ms=wait, now_ms=now)
    await redis_client.zadd(open_rule.redis_key, {"one": now})  # below its limit

    await _assert_wait(
        limiter, redis_client, now, 1_800_500, [*(k for k, _ in saturated), open_rule]
    )
    assert await count(redis_client, open_rule) == 1  # nothing added anywhere


async def test_single_saturated_rule_reports_its_own_wait(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    key = keys.key(rule("t:email", 1, 600), "a")
    now = await redis_now_ms(redis_client)
    await seed_saturated(redis_client, key, wait_ms=4_500, now_ms=now)

    await _assert_wait(limiter, redis_client, now, 4_500, [key])


async def test_lowered_limit_waits_for_enough_entries_to_age_out(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    key = keys.key(rule("t:email", 3, 600), "a")  # limit lowered to 3 with 5 entries present
    now = await redis_now_ms(redis_client)
    ages_ms = [500_000, 400_000, 300_000, 200_000, 100_000]  # oldest first
    await redis_client.zadd(key.redis_key, {f"e{i}": now - age for i, age in enumerate(ages_ms)})

    # 5 - 3 + 1 = 3 entries must expire: the third-oldest (age 300 s) opens at 600 - 300 = 300 s.
    await _assert_wait(limiter, redis_client, now, 300_000, [key])


async def test_entry_exactly_one_window_old_no_longer_counts(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    key = keys.key(rule("t:email", 1, 60), "a")
    now = await redis_now_ms(redis_client)
    await redis_client.zadd(key.redis_key, {"old": now - 60_000})

    await limiter.reserve([key])

    assert await redis_client.zscore(key.redis_key, "old") is None


@pytest.mark.parametrize(
    ("device_wait", "normal_wait", "expected"),
    [(900_500, 300_500, 300_500), (200_500, 700_500, 200_500)],
    ids=["normal-opens-first", "device-opens-first"],
)
async def test_when_both_paths_are_blocked_the_earlier_path_wins(
    limiter: RedisRateLimiter,
    keys: RateLimitKeys,
    redis_client: Redis,
    device_wait: int,
    normal_wait: int,
    expected: int,
) -> None:
    device = [keys.key(rule("t:email_device", 5, 3600), "a")]
    normal = [keys.key(rule("t:email", 15, 3600), "a"), keys.key(rule("t:ip", 50, 900), "b")]
    now = await redis_now_ms(redis_client)
    await seed_saturated(redis_client, device[0], wait_ms=device_wait, now_ms=now)
    await seed_saturated(redis_client, normal[0], wait_ms=normal_wait, now_ms=now)
    await seed_saturated(redis_client, normal[1], wait_ms=normal_wait - 100_000, now_ms=now)

    await _assert_wait(limiter, redis_client, now, expected, device, normal)


async def test_fallback_is_used_only_when_the_primary_path_is_blocked(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    device = [keys.key(rule("t:email_device", 1, 3600), "a")]
    normal = [keys.key(rule("t:email", 5, 3600), "a")]

    first = await limiter.reserve(device, normal)
    second = await limiter.reserve(device, normal)

    assert (first.used_fallback, second.used_fallback) == (False, True)
    assert first.keys == tuple(device)
    assert second.keys == tuple(normal)
    assert await count(redis_client, device[0]) == 1
    assert await count(redis_client, normal[0]) == 1


async def test_reroute_leaves_the_old_path_even_when_the_new_one_is_blocked(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    device = [keys.key(rule("t:email_device", 5, 3600), "a")]
    normal = [keys.key(rule("t:email", 1, 3600), "a")]
    reservation = await limiter.reserve(device)
    now = await redis_now_ms(redis_client)
    await seed_saturated(redis_client, normal[0], wait_ms=300_500, now_ms=now)

    with pytest.raises(RateLimitedError) as error:
        await limiter.reroute(reservation, normal)

    assert error.value.retry_after_s == 301  # the normal path's wait only
    assert await count(redis_client, device[0]) == 0
    assert await redis_client.zscore(normal[0].redis_key, reservation.attempt_id) is None


async def test_reroute_moves_the_attempt(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    device = [keys.key(rule("t:email_device", 5, 3600), "a")]
    normal = [keys.key(rule("t:email", 5, 3600), "a")]
    reservation = await limiter.reserve(device)

    moved = await limiter.reroute(reservation, normal)

    assert moved.attempt_id == reservation.attempt_id
    assert await count(redis_client, device[0]) == 0
    assert await redis_client.zscore(normal[0].redis_key, moved.attempt_id) is not None


async def test_blocked_calls_change_no_entries_or_expiry(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    blocked = keys.key(rule("t:email", 1, 600), "a")
    other = keys.key(rule("t:ip", 5, 600), "b")
    await limiter.reserve([blocked, other])
    before = [await redis_client.zrange(k.redis_key, 0, -1) for k in (blocked, other)]
    ttl_before = await redis_client.pttl(other.redis_key)

    await blocked_wait(limiter, [blocked, other])

    after = [await redis_client.zrange(k.redis_key, 0, -1) for k in (blocked, other)]
    assert after == before
    assert await redis_client.pttl(other.redis_key) <= ttl_before


def test_each_script_reads_the_redis_clock_exactly_once() -> None:
    assert RESERVE_SCRIPT.count("redis.call('TIME')") == 1
    assert REROUTE_SCRIPT.count("redis.call('TIME')") == 1
    assert "TIME" not in RELEASE_SCRIPT


async def test_twenty_simultaneous_blocked_requests_get_the_same_retry_after(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    key = keys.key(rule("t:email", 2, 600), "a")
    now = await redis_now_ms(redis_client)
    await seed_saturated(redis_client, key, wait_ms=45_500, now_ms=now)

    results = await asyncio.gather(
        *(limiter.reserve([key]) for _ in range(20)), return_exceptions=True
    )

    assert all(isinstance(r, RateLimitedError) and r.retry_after_s == 46 for r in results)
    assert await count(redis_client, key) == 2


# ── Concurrency ────────────────────────────────────────────────


async def test_concurrent_reservations_never_exceed_the_limit(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    key = keys.key(rule("t:email", 5, 600), "a")

    results = await asyncio.gather(
        *(limiter.reserve([key]) for _ in range(50)), return_exceptions=True
    )

    assert sum(not isinstance(r, BaseException) for r in results) == 5
    assert all(isinstance(r, RateLimitedError) for r in results if isinstance(r, BaseException))
    assert await count(redis_client, key) == 5


async def test_two_api_processes_share_one_limit(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis
) -> None:
    other_client = Redis.from_url(TEST_REDIS_URL, socket_connect_timeout=2, socket_timeout=2)
    other = RedisRateLimiter(other_client, timeout_s=2)
    key = keys.key(rule("t:email", 5, 600), "a")
    try:
        results = await asyncio.gather(
            *(lim.reserve([key]) for _ in range(25) for lim in (limiter, other)),
            return_exceptions=True,
        )
    finally:
        await other_client.aclose()

    assert sum(not isinstance(r, BaseException) for r in results) == 5
    assert await count(redis_client, key) == 5


# ── Identifiers and keys ───────────────────────────────────────


async def test_redis_never_receives_identifiers(
    limiter: RedisRateLimiter, keys: RateLimitKeys, redis_client: Redis, redis_namespace: str
) -> None:
    sent: list[str] = []
    for name in ("_reserve", "_reroute", "_release"):
        original = getattr(limiter, name)

        def spy(*, keys: list[str], args: list[object], _original: object = original) -> object:
            sent.extend(str(item) for item in (*keys, *args))
            assert callable(_original)
            return _original(keys=keys, args=args)

        setattr(limiter, name, spy)

    email, ip = "Sentinel.User@Example.Test", "203.0.113.77"
    path = [keys.key(rule("t:email", 5, 600), email), keys.key(rule("t:ip", 5, 600), ip)]
    other = [keys.key(rule("t:email_ip", 5, 600), email, ip)]
    reservation = await limiter.reserve(path)
    moved = await limiter.reroute(reservation, other)
    await limiter.release(moved)

    stored = [k.decode() async for k in redis_client.scan_iter(match=f"{redis_namespace}:*")]
    for text in (*sent, *stored):
        for identifier in (email, email.lower(), "sentinel", ip, "203.0.113"):
            assert identifier not in text
    assert sent  # the spy saw the calls


def test_keys_require_an_identifier() -> None:
    with pytest.raises(ValueError, match="global keys are not allowed"):
        RateLimitKeys(HMAC_KEY).key(rule("t:global", 60, 60))


def test_the_same_identifier_is_unlinkable_across_rules() -> None:
    builder = RateLimitKeys(HMAC_KEY)
    a = builder.key(rule("login:email", 5, 60), "alice@example.test")
    b = builder.key(rule("register:email", 5, 60), "alice@example.test")

    assert a.redis_key.rsplit(":", 1)[1] != b.redis_key.rsplit(":", 1)[1]
    assert builder.key(rule("x", 1, 1), "ab", "c") != builder.key(rule("x", 1, 1), "a", "bc")


# ── Redis failures ─────────────────────────────────────────────


async def test_unreachable_redis_fails_closed_quickly(json_logs: LogReader) -> None:
    client = Redis.from_url(UNREACHABLE_REDIS_URL, socket_connect_timeout=0.2)
    limiter = RedisRateLimiter(client, timeout_s=0.5)
    key = RateLimitKeys(HMAC_KEY).key(rule("t:email", 5, 60), "a")
    started = time.perf_counter()
    try:
        with pytest.raises(RateLimiterUnavailableError):
            await limiter.reserve([key])
    finally:
        await client.aclose()

    assert time.perf_counter() - started < 1.5
    logs = json_logs()
    assert [
        (e["event"], e["operation"]) for e in logs if e["event"] == "rate_limiter_unavailable"
    ] == [("rate_limiter_unavailable", "reserve")]
    assert "127.0.0.1" not in str(logs)


@pytest.fixture
async def silent_redis_url() -> AsyncIterator[str]:
    """A TCP server that accepts connections and never answers."""

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.read(1 << 16)
        await asyncio.sleep(3600)

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"redis://127.0.0.1:{port}/15"
    finally:
        server.close()


async def test_slow_redis_is_cut_off_by_the_timeout(silent_redis_url: str) -> None:
    client = Redis.from_url(silent_redis_url, socket_connect_timeout=2, socket_timeout=30)
    limiter = RedisRateLimiter(client, timeout_s=0.3)
    key = RateLimitKeys(HMAC_KEY).key(rule("t:email", 5, 60), "a")
    started = time.perf_counter()
    try:
        with pytest.raises(RateLimiterUnavailableError):
            await limiter.reserve([key])
    finally:
        await client.aclose()

    assert time.perf_counter() - started < 1.0


async def test_release_failure_is_logged_and_never_raised(json_logs: LogReader) -> None:
    client = Redis.from_url(UNREACHABLE_REDIS_URL, socket_connect_timeout=0.2)
    limiter = RedisRateLimiter(client, timeout_s=0.5)
    key = RateLimitKeys(HMAC_KEY).key(rule("t:email", 5, 60), "alice@example.test")
    from visioniq.core.security.rate_limit import Reservation

    try:
        await limiter.release(Reservation("attempt", (key,)))
    finally:
        await client.aclose()

    failures = [e for e in json_logs() if e["event"] == "rate_limit_release_failed"]
    assert failures == [failures[0]]
    assert failures[0]["rules"] == ["t:email"]
    assert "alice" not in str(failures)


# ── Retry-After rounding and the HTTP response ─────────────────


@pytest.mark.parametrize(
    ("wait_ms", "seconds"),
    [(1, 1), (999, 1), (1000, 1), (1001, 2), (4500, 5), (3_600_000, 3600)],
)
def test_retry_after_rounds_up_to_whole_seconds(wait_ms: int, seconds: int) -> None:
    assert retry_after_seconds(wait_ms) == seconds


@pytest.mark.parametrize("wait_ms", [0, -1])
def test_a_blocked_result_without_a_positive_wait_is_a_bug(wait_ms: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        retry_after_seconds(wait_ms)


async def test_rate_limited_response_has_retry_after_and_reveals_no_rule(tmp_path: Path) -> None:
    app: FastAPI = create_app(make_settings(tmp_path, **JSON_LOGGING))

    async def limited() -> None:
        raise RateLimitedError(4500)

    app.add_api_route("/api/v1/_test/limited", limited)
    async with running_client(app) as client:
        response: httpx.Response = await client.get("/api/v1/_test/limited")

    assert response.status_code == 429
    assert response.headers["retry-after"] == "5"
    assert response.json()["error"]["code"] == "rate_limited"
    assert "login" not in response.text
    assert "email" not in response.text


async def test_empty_paths_are_programming_errors(
    limiter: RedisRateLimiter, keys: RateLimitKeys
) -> None:
    with pytest.raises(ValueError, match="at least one rule"):
        await limiter.reserve([])
    reservation = await limiter.reserve([keys.key(rule("t:email", 5, 60), "a")])
    with pytest.raises(ValueError, match="at least one rule"):
        await limiter.reroute(reservation, [])


async def test_releasing_an_empty_reservation_sends_nothing(limiter: RedisRateLimiter) -> None:
    from visioniq.core.security.rate_limit import Reservation

    async def must_not_run(**kwargs: object) -> object:
        raise AssertionError("no Redis call expected")

    limiter._release = must_not_run  # type: ignore[assignment]

    await limiter.release(Reservation("attempt", ()))


async def test_an_unexpected_script_reply_fails_closed(
    limiter: RedisRateLimiter, keys: RateLimitKeys, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def garbage(**kwargs: object) -> object:
        return b"OK"

    monkeypatch.setattr(limiter, "_reserve", garbage)

    with pytest.raises(RateLimiterUnavailableError):
        await limiter.reserve([keys.key(rule("t:email", 5, 60), "a")])
