"""Registration admission and settlement: real Redis, cheap Argon2, a fake repository."""

import asyncio
from collections.abc import AsyncIterator
from ipaddress import IPv4Address
from pathlib import Path

import pytest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy.exc import OperationalError

from tests.admission_support import (
    NO_IP,
    PASSWORD,
    BlockingArgon2,
    Env,
    build_env,
    client_ip,
    wait_until,
)
from tests.conftest import TEST_REDIS_URL, LogReader, make_production_settings
from visioniq.core.config import Environment
from visioniq.core.errors import ConflictError, RateLimitedError, ServiceUnavailableError
from visioniq.core.security.client_address import ClientAddress, ClientIpUnavailable
from visioniq.core.security.passwords import HashingCapacityError
from visioniq.core.security.rate_limit import RateLimiterUnavailableError, RedisRateLimiter
from visioniq.modules.identity.admission import should_release_registration

pytestmark = pytest.mark.integration

EMAIL = "new.user@example.test"
WINDOW_MS = 3_600_000


@pytest.fixture
async def env(redis_client: Redis, redis_namespace: str) -> AsyncIterator[Env]:
    environment = await build_env(redis_client, redis_namespace)
    yield environment
    environment.hasher.close()


class FakeAccounts:
    """Stands in for the one transaction that inserts user, workspace and session."""

    def __init__(self) -> None:
        self.emails: set[str] = set()

    async def create(self, env: Env, email: str, failure: str | None = None) -> None:
        env.inserts += 1
        if failure == "database":
            raise OperationalError("INSERT INTO users ...", {}, Exception("server closed"))
        if failure == "commit":
            raise OperationalError("COMMIT", {}, Exception("connection lost during commit"))
        if failure == "bug":
            raise RuntimeError("unexpected")
        if email in self.emails:
            raise ConflictError("An account with this email already exists.")
        self.emails.add(email)


async def register(
    env: Env,
    email: str = EMAIL,
    *,
    client: ClientAddress = NO_IP,
    accounts: FakeAccounts | None = None,
    failure: str | None = None,
) -> str:
    """What a registration route will do: admit, hash, then one transaction."""
    accounts = accounts or FakeAccounts()
    async with env.admission.registration(email=email, client=client) as attempt:
        password_hash = await attempt.hash_password(PASSWORD)
        await accounts.create(env, email, failure)
        return password_hash


async def assert_bounded_ttls(env: Env) -> None:
    keys = await env.all_keys()
    for key in keys:
        ttl = await env.redis.pttl(key)
        assert 0 < ttl <= WINDOW_MS, (key, ttl)  # never -1 (no expiry)


# ── Outcomes ───────────────────────────────────────────────────


async def test_successful_registration_keeps_its_entries(env: Env) -> None:
    password_hash = await register(env, client=client_ip(1))

    assert password_hash.startswith("$argon2id$")
    assert await env.rule_entries("register:email") == 1
    assert await env.rule_entries("register:ip") == 1
    await assert_bounded_ttls(env)


async def test_duplicate_email_is_hashed_and_counted(env: Env) -> None:
    accounts = FakeAccounts()
    await register(env, accounts=accounts)

    with pytest.raises(ConflictError):
        await register(env, accounts=accounts)

    assert env.hasher.started == 2  # the duplicate costs the same time as a new account
    assert len(accounts.emails) == 1
    assert await env.rule_entries("register:email") == 2


async def test_fourth_attempt_for_an_email_is_rejected_before_hashing(env: Env) -> None:
    accounts = FakeAccounts()
    await register(env, accounts=accounts, client=client_ip(1))
    for i in (2, 3):
        with pytest.raises(ConflictError):
            await register(env, accounts=accounts, client=client_ip(i))

    with pytest.raises(RateLimitedError):
        await register(env, accounts=accounts, client=client_ip(4))

    assert env.hasher.started == 3
    assert env.inserts == 3


@pytest.fixture
def blocking(env: Env, monkeypatch: pytest.MonkeyPatch) -> BlockingArgon2:
    fake = BlockingArgon2()
    monkeypatch.setattr(env.hasher, "_argon2", fake)
    monkeypatch.setattr(env.hasher, "_queue_timeout_s", 0.1)
    return fake


async def _occupy_registration_slots(env: Env, blocking: BlockingArgon2) -> list[asyncio.Task[str]]:
    holders = [
        asyncio.create_task(register(env, f"holder{i}@example.test")) for i in range(2)
    ]  # concurrency 4 -> registration share 2
    await wait_until(lambda: blocking.running == 2)
    return holders


async def test_queue_timeout_releases_and_the_retry_is_not_penalised(
    env: Env, blocking: BlockingArgon2, monkeypatch: pytest.MonkeyPatch
) -> None:
    holders = await _occupy_registration_slots(env, blocking)

    with pytest.raises(HashingCapacityError):
        await register(env)

    assert await env.rule_entries("register:email") == 2  # only the two holders
    assert env.inserts == 0
    blocking.release.set()
    await asyncio.gather(*holders)

    monkeypatch.setattr(env.hasher, "_queue_timeout_s", 2)
    await register(env)
    assert await env.rule_entries("register:email") == 3  # holders + this one success


@pytest.mark.parametrize("failure", ["database", "commit", "bug"])
async def test_failures_after_hashing_keep_the_entries(env: Env, failure: str) -> None:
    with pytest.raises((OperationalError, RuntimeError)):
        await register(env, failure=failure)

    assert env.hasher.started == 1
    assert await env.rule_entries("register:email") == 1
    await assert_bounded_ttls(env)


async def test_unexpected_error_before_hashing_releases(env: Env) -> None:
    with pytest.raises(RuntimeError, match="before hashing"):
        async with env.admission.registration(email=EMAIL, client=NO_IP):
            raise RuntimeError("before hashing")

    assert await env.rule_entries("register:email") == 0


# ── Cancellation ───────────────────────────────────────────────


async def test_cancelled_while_waiting_for_a_slot_releases(
    env: Env, blocking: BlockingArgon2, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(env.hasher, "_queue_timeout_s", 5)
    holders = await _occupy_registration_slots(env, blocking)
    waiting = asyncio.create_task(register(env))
    await wait_until(lambda: env.hasher.started == 2)
    await asyncio.sleep(0.05)
    assert await env.rule_entries("register:email") == 3

    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)

    assert waiting.cancelled()
    assert env.hasher.started == 2  # never started
    assert await env.rule_entries("register:email") == 2  # released despite the cancellation
    blocking.release.set()
    await asyncio.gather(*holders)


async def test_cancelled_during_hashing_keeps_entries_and_the_slot(
    env: Env, blocking: BlockingArgon2, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = asyncio.create_task(register(env, "a@example.test"))
    second = asyncio.create_task(register(env, "b@example.test"))
    await wait_until(lambda: blocking.running == 2)

    first.cancel()
    second.cancel()
    await asyncio.gather(first, second, return_exceptions=True)

    assert await env.rule_entries("register:email") == 2  # hashing had started: kept
    with pytest.raises(HashingCapacityError):  # slots stay taken until the threads finish
        await register(env, "c@example.test")
    blocking.release.set()
    await wait_until(lambda: blocking.finished == 2)
    monkeypatch.setattr(env.hasher, "_queue_timeout_s", 2)
    await register(env, "c@example.test")


async def test_cancelled_during_the_insert_keeps(env: Env) -> None:
    inserting = asyncio.Event()

    async def slow_insert() -> None:
        async with env.admission.registration(email=EMAIL, client=NO_IP) as attempt:
            await attempt.hash_password(PASSWORD)
            inserting.set()
            await asyncio.sleep(3600)  # the transaction never commits

    task = asyncio.create_task(slow_insert())
    await inserting.wait()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    assert await env.rule_entries("register:email") == 1


# ── Redis failures ─────────────────────────────────────────────


async def test_redis_down_at_release_keeps_the_result_and_entries_expire(
    env: Env,
    blocking: BlockingArgon2,
    monkeypatch: pytest.MonkeyPatch,
    json_logs: LogReader,
) -> None:
    holders = await _occupy_registration_slots(env, blocking)

    async def broken(**kwargs: object) -> object:
        raise RedisConnectionError("connection reset")

    monkeypatch.setattr(env.limiter, "_release", broken)
    with pytest.raises(HashingCapacityError):  # the case's own result is unchanged
        await register(env)

    assert await env.rule_entries("register:email") == 3  # not released...
    await assert_bounded_ttls(env)  # ...but every entry expires within the window
    failures = [e for e in json_logs() if e["event"] == "rate_limit_release_failed"]
    assert len(failures) == 1
    assert failures[0]["rules"] == ["register:email"]
    assert "new.user" not in str(failures)
    blocking.release.set()
    await asyncio.gather(*holders)


async def test_redis_down_at_admission_does_no_work(
    redis_client: Redis, redis_namespace: str
) -> None:
    down = Redis.from_url("redis://127.0.0.1:1/15", socket_connect_timeout=0.2)
    env = await build_env(
        redis_client, redis_namespace, limiter=RedisRateLimiter(down, timeout_s=0.5)
    )
    try:
        with pytest.raises(RateLimiterUnavailableError):
            await register(env)
    finally:
        env.hasher.close()
        await down.aclose()

    assert env.hasher.started == 0
    assert env.inserts == 0


# ── Concurrency ────────────────────────────────────────────────


async def test_concurrent_registrations_of_one_email_reach_hashing_three_times(
    env: Env, redis_namespace: str
) -> None:
    other_client = Redis.from_url(TEST_REDIS_URL, socket_connect_timeout=2, socket_timeout=2)
    other = await build_env(
        other_client, redis_namespace, limiter=RedisRateLimiter(other_client, timeout_s=2)
    )
    accounts = FakeAccounts()
    try:
        results = await asyncio.gather(
            *(
                register(e, client=client_ip(i), accounts=accounts)
                for i in range(15)
                for e in (env, other)
            ),
            return_exceptions=True,
        )
    finally:
        other.hasher.close()
        await other_client.aclose()

    kinds = [type(r).__name__ for r in results]
    assert env.hasher.started + other.hasher.started == 3
    assert kinds.count("str") == 1  # one account created
    assert kinds.count("ConflictError") == 2
    assert kinds.count("RateLimitedError") == 27
    assert len(accounts.emails) == 1


async def test_concurrent_registrations_from_one_ip_reach_hashing_twenty_times(env: Env) -> None:
    results = await asyncio.gather(
        *(register(env, f"user{i}@example.test", client=client_ip(1)) for i in range(50)),
        return_exceptions=True,
    )

    assert env.hasher.started == 20
    assert sum(isinstance(r, str) for r in results) == 20
    assert sum(isinstance(r, RateLimitedError) for r in results) == 30


async def test_counts_never_exceed_the_limit_with_timeouts_and_completions(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(env.hasher, "_queue_timeout_s", 0.01)
    samples: list[int] = []
    done = asyncio.Event()

    async def sampler() -> None:
        while not done.is_set():
            samples.append(await env.rule_entries("register:email"))
            await asyncio.sleep(0)

    sampling = asyncio.create_task(sampler())
    results = await asyncio.gather(
        *(register(env, accounts=FakeAccounts()) for _ in range(40)), return_exceptions=True
    )
    done.set()
    await sampling

    kept = sum(not isinstance(r, RateLimitedError | HashingCapacityError) for r in results)
    assert max(samples) <= 3
    assert await env.rule_entries("register:email") == kept <= 3
    await assert_bounded_ttls(env)


@pytest.mark.parametrize(("hashing_started", "release"), [(False, True), (True, False)])
def test_registration_settlement_rule(hashing_started: bool, release: bool) -> None:
    assert should_release_registration(hashing_started=hashing_started) is release


# ── Client IP policy ───────────────────────────────────────────


@pytest.fixture
async def production_env(redis_client: Redis, redis_namespace: str) -> AsyncIterator[Env]:
    environment = await build_env(
        redis_client,
        redis_namespace,
        environment=Environment.PRODUCTION,
        settings=make_production_settings(Path("unused")),
    )
    yield environment
    environment.hasher.close()


@pytest.mark.parametrize("reason", list(ClientIpUnavailable))
async def test_production_rejects_registration_without_a_reliable_ip(
    production_env: Env, monkeypatch: pytest.MonkeyPatch, reason: ClientIpUnavailable
) -> None:
    redis_calls: list[str] = []
    for name in ("_reserve", "_reroute", "_release"):
        monkeypatch.setattr(
            production_env.limiter, name, lambda n=name, **kw: redis_calls.append(n)
        )

    with pytest.raises(ServiceUnavailableError) as error:
        await register(production_env, client=ClientAddress(None, reason))

    assert type(error.value) is ServiceUnavailableError
    assert production_env.hasher.started == 0
    assert production_env.inserts == 0
    assert redis_calls == []


async def test_production_admits_registration_through_the_trusted_proxy(
    production_env: Env,
) -> None:
    await register(production_env, client=ClientAddress(IPv4Address("203.0.113.9")))

    assert await production_env.rule_names() == ["register:email", "register:ip"]


async def test_development_without_a_proxy_limits_by_email_only(env: Env) -> None:
    await register(env)

    assert await env.rule_names() == ["register:email"]


class _RejectingExecutor:
    def submit(self, *args: object, **kwargs: object) -> object:
        raise RuntimeError("executor rejected the work")


async def test_failed_hash_submission_is_released_not_counted(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(env.hasher, "_executor", _RejectingExecutor())

    with pytest.raises(RuntimeError, match="executor rejected the work"):
        await register(env, client=client_ip(1))

    assert env.hasher.started == 0
    assert env.inserts == 0
    assert await env.rule_entries("register:email") == 0
    assert await env.rule_entries("register:ip") == 0


async def test_no_hashing_after_settlement(env: Env) -> None:
    async with env.admission.registration(email=EMAIL, client=client_ip(1)) as attempt:
        pass  # leaves the block before hashing: released

    with pytest.raises(RuntimeError, match="already settled"):
        await attempt.hash_password(PASSWORD)  # would bypass the registration limits

    assert env.hasher.started == 0
    assert await env.rule_entries("register:email") == 0
