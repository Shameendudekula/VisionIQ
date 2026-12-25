"""Two-stage login admission and settlement: real Redis, cheap Argon2, no routes, no SQL."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from datetime import timedelta
from ipaddress import IPv4Address
from pathlib import Path

import pytest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy.exc import OperationalError

from tests.admission_support import (
    CHEAP,
    NO_IP,
    NOW,
    PASSWORD,
    SECURITY_KEYS,
    BlockingArgon2,
    CountingHasher,
    Env,
    RecordingArgon2,
    build_env,
    client_ip,
    make_user,
    wait_until,
)
from tests.conftest import TEST_REDIS_URL, LogReader, make_production_settings, make_settings
from visioniq.core.config import Environment
from visioniq.core.errors import RateLimitedError, ServiceUnavailableError
from visioniq.core.security.client_address import ClientAddress, ClientIpUnavailable
from visioniq.core.security.device_cookies import issue_device_token
from visioniq.core.security.passwords import Argon2Parameters, HashingCapacityError
from visioniq.core.security.rate_limit import (
    RateLimiterUnavailableError,
    RateLimitKeys,
    RedisRateLimiter,
)
from visioniq.modules.identity.admission import (
    AuthAdmission,
    LoginAttempt,
    LoginOutcome,
    LoginPath,
    LoginRules,
    RegistrationRules,
    UserCredentials,
    VerificationRules,
    should_release_login,
)

pytestmark = pytest.mark.integration

VICTIM = "victim@example.test"
WRONG = "wrong password guess"
NORMAL_RULES = ("login:email", "login:email_ip", "login:ip")
DEVICE_RULES = ("login:email_device", "login:ip_device")


@pytest.fixture
async def env(redis_client: Redis, redis_namespace: str) -> AsyncIterator[Env]:
    environment = await build_env(redis_client, redis_namespace)
    yield environment
    environment.hasher.close()


async def login(
    env: Env,
    email: str = VICTIM,
    password: str = WRONG,
    *,
    client: ClientAddress = NO_IP,
    device_token: str | None = None,
    user: UserCredentials | None = None,
) -> LoginOutcome:
    """What a login route will do: admit, look up, confirm, verify, issue a session."""
    async with env.admission.login(
        email=email, client=client, device_token=device_token
    ) as attempt:
        env.lookups += 1  # the PostgreSQL lookup happens only inside the admitted block
        confirmed = await attempt.confirm(user)
        result = await confirmed.verify(password)
        if result.outcome is LoginOutcome.VERIFIED:
            confirmed.session_issued()
        return result.outcome


def path_of(attempt: LoginAttempt) -> LoginPath:
    """The attempt's current path (it can change on confirm(); avoids stale type narrowing)."""
    return attempt.path


async def admitted_count(attempts: Sequence[object]) -> int:
    return sum(not isinstance(result, BaseException) for result in attempts)


async def run_sequentially(env: Env, calls: list[dict[str, object]]) -> int:
    admitted = 0
    for call in calls:
        try:
            await login(env, **call)  # type: ignore[arg-type]
        except RateLimitedError:
            continue
        admitted += 1
    return admitted


async def entries(env: Env, rules: tuple[str, ...]) -> int:
    return sum([await env.rule_entries(rule) for rule in rules])


# ── Stage 1: no database work for blocked requests ─────────────


async def test_an_account_at_its_limit_costs_no_database_lookup(env: Env) -> None:
    for _ in range(15):
        assert await login(env) is LoginOutcome.UNKNOWN_EMAIL

    with pytest.raises(RateLimitedError):
        await login(env)

    assert env.lookups == 15
    assert env.hasher.started == 15


async def test_an_ip_at_its_limit_costs_no_database_lookup(env: Env) -> None:
    for i in range(50):
        await login(env, f"user{i}@example.test", client=client_ip(1))

    with pytest.raises(RateLimitedError):
        await login(env, "another@example.test", client=client_ip(1))

    assert env.lookups == 50


async def test_concurrent_attempts_get_exactly_the_account_limit(env: Env) -> None:
    results = await asyncio.gather(*(login(env) for _ in range(50)), return_exceptions=True)

    assert await admitted_count(results) == 15
    assert all(isinstance(r, RateLimitedError) for r in results if isinstance(r, BaseException))
    assert env.lookups == 15


async def test_two_api_processes_share_the_account_limit(env: Env, redis_namespace: str) -> None:
    other_client = Redis.from_url(TEST_REDIS_URL, socket_connect_timeout=2, socket_timeout=2)
    other = await build_env(
        other_client, redis_namespace, limiter=RedisRateLimiter(other_client, timeout_s=2)
    )
    try:
        results = await asyncio.gather(
            *(login(e) for _ in range(25) for e in (env, other)), return_exceptions=True
        )
    finally:
        other.hasher.close()
        await other_client.aclose()

    assert await admitted_count(results) == 15
    assert env.lookups + other.lookups == 15


# ── Stage 2: device-path confirmation ──────────────────────────


async def test_confirmed_device_path_counts_only_device_rules(env: Env) -> None:
    user = make_user()
    token = env.admission.issue_device_token(email=VICTIM, user=user)

    async with env.admission.login(email=VICTIM, client=client_ip(1), device_token=token) as a:
        assert path_of(a) is LoginPath.DEVICE
        confirmed = await a.confirm(user)
        assert path_of(a) is LoginPath.DEVICE
        assert (await confirmed.verify(WRONG)).outcome is LoginOutcome.WRONG_PASSWORD

    assert await entries(env, DEVICE_RULES) == 2
    assert await entries(env, NORMAL_RULES) == 0


@pytest.mark.parametrize("account", ["password-changed", "deleted"])
async def test_revoked_device_token_is_moved_to_the_normal_path(env: Env, account: str) -> None:
    user = make_user()
    token = env.admission.issue_device_token(email=VICTIM, user=user)
    current = (
        UserCredentials(
            id=user.id,
            password_hash=make_user("new password").password_hash,
            is_active=True,
            email_verified=True,
        )
        if account == "password-changed"
        else None
    )

    async with env.admission.login(email=VICTIM, client=client_ip(1), device_token=token) as a:
        assert path_of(a) is LoginPath.DEVICE  # provisional, from the MAC alone
        confirmed = await a.confirm(current)
        assert path_of(a) is LoginPath.NORMAL
        await confirmed.verify(WRONG)

    assert await entries(env, DEVICE_RULES) == 0
    assert await entries(env, NORMAL_RULES) == 3


async def test_reroute_into_a_full_normal_path_is_rejected_and_holds_nothing(env: Env) -> None:
    for _ in range(15):
        await login(env)  # fill login:email (no IP in this environment)
    user = make_user()
    stale = env.admission.issue_device_token(email=VICTIM, user=user)
    changed = UserCredentials(
        id=user.id,
        password_hash=make_user("new").password_hash,
        is_active=True,
        email_verified=True,
    )
    started_before = env.hasher.started

    with pytest.raises(RateLimitedError):
        await login(env, device_token=stale, user=changed)

    assert await env.rule_entries("login:email_device") == 0
    assert await env.rule_entries("login:email") == 15
    assert env.hasher.started == started_before  # verification never ran


@pytest.mark.parametrize("token_kind", ["other-email", "expired", "tampered"])
async def test_invalid_device_tokens_select_the_normal_path_before_lookup(
    env: Env, token_kind: str
) -> None:
    user = make_user()
    if token_kind == "other-email":
        token = env.admission.issue_device_token(email="someone@example.test", user=user)
    elif token_kind == "expired":
        token = issue_device_token(
            SECURITY_KEYS,
            email=VICTIM,
            user_id=user.id,
            password_hash=user.password_hash,
            now=NOW - timedelta(days=31),
        )
    else:
        token = env.admission.issue_device_token(email=VICTIM, user=user)
        parts = token.split(".")
        parts[3] = parts[3][::-1]
        token = ".".join(parts)

    async with env.admission.login(email=VICTIM, client=NO_IP, device_token=token) as attempt:
        assert attempt.path is LoginPath.NORMAL


# ── Fallback and settlement ────────────────────────────────────


async def test_both_paths_full_is_rejected_without_lookup(env: Env) -> None:
    user = make_user()
    token = env.admission.issue_device_token(email=VICTIM, user=user)
    for _ in range(15):
        await login(env, user=user)
    for _ in range(5):
        await login(env, device_token=token, user=user)
    lookups = env.lookups

    with pytest.raises(RateLimitedError) as error:
        await login(env, device_token=token, user=user)

    assert env.lookups == lookups
    assert 0 < error.value.retry_after_s <= 3600


async def test_success_after_fallback_releases_only_the_normal_entries(env: Env) -> None:
    user = make_user()
    token = env.admission.issue_device_token(email=VICTIM, user=user)
    for _ in range(5):
        await login(env, device_token=token, user=user)  # device allowance used up

    outcome = await login(env, password=PASSWORD, device_token=token, user=user)

    assert outcome is LoginOutcome.VERIFIED
    assert await env.rule_entries("login:email_device") == 5
    assert await env.rule_entries("login:email") == 0


async def test_success_releases_and_failure_keeps(env: Env) -> None:
    user = make_user()

    assert await login(env, password=PASSWORD, user=user) is LoginOutcome.VERIFIED
    assert await env.rule_entries("login:email") == 0
    assert await login(env, password=WRONG, user=user) is LoginOutcome.WRONG_PASSWORD
    assert await env.rule_entries("login:email") == 1


async def test_inactive_account_with_correct_password_counts_as_a_failure(env: Env) -> None:
    assert (
        await login(env, password=PASSWORD, user=make_user(active=False))
        is LoginOutcome.INACTIVE_ACCOUNT
    )
    assert await env.rule_entries("login:email") == 1


async def test_outdated_hash_parameters_are_reported_for_rehash(env: Env) -> None:
    weaker = Argon2Parameters(
        time_cost=2, memory_cost_kib=8, parallelism=1, salt_len=16, hash_len=32
    )
    assert weaker != CHEAP
    old = CountingHasher(concurrency=2, queue_timeout_s=2, parameters=weaker)
    try:
        user = UserCredentials(
            id=make_user().id,
            password_hash=await old.hash(PASSWORD),
            is_active=True,
            email_verified=True,
        )
    finally:
        old.close()

    async with env.admission.login(email=VICTIM, client=NO_IP, device_token=None) as attempt:
        result = await (await attempt.confirm(user)).verify(PASSWORD)

    assert result.outcome is LoginOutcome.VERIFIED
    assert result.needs_rehash


async def test_error_before_verification_releases(env: Env) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        async with env.admission.login(email=VICTIM, client=NO_IP, device_token=None):
            raise RuntimeError("boom")

    assert await env.rule_entries("login:email") == 0


async def test_error_after_verification_keeps(env: Env) -> None:
    async def verify_then_fail() -> None:
        async with env.admission.login(email=VICTIM, client=NO_IP, device_token=None) as attempt:
            confirmed = await attempt.confirm(make_user())
            await confirmed.verify(PASSWORD)
            raise RuntimeError("session insert failed")

    with pytest.raises(RuntimeError, match="session insert failed"):
        await verify_then_fail()

    assert await env.rule_entries("login:email") == 1


async def test_database_error_at_lookup_releases(env: Env) -> None:
    with pytest.raises(OperationalError):
        async with env.admission.login(email=VICTIM, client=NO_IP, device_token=None):
            raise OperationalError("SELECT ...", {}, Exception("connection refused"))

    assert await env.rule_entries("login:email") == 0


async def test_hashing_queue_timeout_releases(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_capacity(*args: object, **kwargs: object) -> bool:
        raise HashingCapacityError

    monkeypatch.setattr(env.hasher, "verify", no_capacity)

    with pytest.raises(HashingCapacityError):
        await login(env, user=make_user())

    assert await env.rule_entries("login:email") == 0


async def test_cancellation_before_verification_releases(env: Env) -> None:
    entered = asyncio.Event()

    async def slow_lookup() -> None:
        async with env.admission.login(email=VICTIM, client=NO_IP, device_token=None):
            entered.set()
            await asyncio.sleep(3600)

    task = asyncio.create_task(slow_lookup())
    await entered.wait()
    assert await env.rule_entries("login:email") == 1

    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    assert await env.rule_entries("login:email") == 0


async def test_stages_can_only_run_once_and_in_order(env: Env) -> None:
    async with env.admission.login(email=VICTIM, client=NO_IP, device_token=None) as attempt:
        confirmed = await attempt.confirm(make_user())
        with pytest.raises(RuntimeError):
            await attempt.confirm(None)
        with pytest.raises(RuntimeError, match="verified password"):
            confirmed.session_issued()
        await confirmed.verify(WRONG)
        with pytest.raises(RuntimeError):
            await confirmed.verify(WRONG)


@pytest.mark.parametrize(
    ("session_issued", "verification_started", "release"),
    [(True, True, True), (False, False, True), (False, True, False)],
)
def test_login_settlement_rule(
    session_issued: bool, verification_started: bool, release: bool
) -> None:
    assert (
        should_release_login(
            session_issued=session_issued, verification_started=verification_started
        )
        is release
    )


async def test_unknown_and_existing_emails_are_indistinguishable(
    redis_client: Redis, redis_namespace: str
) -> None:
    existing = await build_env(redis_client, f"{redis_namespace}:existing")
    unknown = await build_env(redis_client, f"{redis_namespace}:unknown")
    try:
        known_outcome = await login(
            existing, "a@example.test", client=client_ip(1), user=make_user()
        )
        unknown_outcome = await login(unknown, "a@example.test", client=client_ip(1), user=None)
    finally:
        existing.hasher.close()
        unknown.hasher.close()

    assert (known_outcome, unknown_outcome) == (
        LoginOutcome.WRONG_PASSWORD,
        LoginOutcome.UNKNOWN_EMAIL,
    )
    assert await existing.rule_names() == await unknown.rule_names()
    assert await existing.rule_names() == ["login:email", "login:email_ip", "login:ip"]
    assert existing.lookups == unknown.lookups == 1
    assert existing.hasher.started == unknown.hasher.started == 1
    assert await entries(existing, NORMAL_RULES) == await entries(unknown, NORMAL_RULES) == 3


async def test_concurrent_mixed_attempts_never_hold_entries_on_both_paths(env: Env) -> None:
    user = make_user()
    valid = env.admission.issue_device_token(email=VICTIM, user=user)
    old_user = UserCredentials(
        id=user.id,
        password_hash=make_user("old").password_hash,
        is_active=True,
        email_verified=True,
    )
    revoked = env.admission.issue_device_token(email=VICTIM, user=old_user)
    tokens = [valid, revoked, None]

    results = await asyncio.gather(
        *(login(env, device_token=tokens[i % 3], user=user) for i in range(100)),
        return_exceptions=True,
    )

    admitted = await admitted_count(results)
    device = await env.rule_members("login:email_device")
    normal = await env.rule_members("login:email")
    assert not device & normal
    assert len(device) <= 5
    assert len(normal) <= 15
    assert len(device) + len(normal) == admitted
    assert 15 <= admitted <= 20  # the account ceiling


# ── Stolen device cookies ──────────────────────────────────────


async def test_stolen_cookie_from_rotating_ips_never_exceeds_20_guesses(env: Env) -> None:
    user = make_user()
    stolen = env.admission.issue_device_token(email=VICTIM, user=user)

    admitted = await run_sequentially(
        env, [{"device_token": stolen, "user": user, "client": client_ip(i)} for i in range(30)]
    )

    assert admitted == 20


async def test_cookie_copied_to_ten_machines_still_gets_20(env: Env) -> None:
    user = make_user()
    stolen = env.admission.issue_device_token(email=VICTIM, user=user)

    admitted = await run_sequentially(
        env,
        [{"device_token": stolen, "user": user, "client": client_ip(i % 10)} for i in range(40)],
    )

    assert admitted == 20


async def test_three_stolen_cookies_share_one_device_allowance(env: Env) -> None:
    user = make_user()
    cookies = [env.admission.issue_device_token(email=VICTIM, user=user) for _ in range(3)]
    assert len(set(cookies)) == 3

    admitted = await run_sequentially(
        env,
        [{"device_token": cookies[i % 3], "user": user, "client": client_ip(i)} for i in range(40)],
    )

    assert admitted == 20


async def test_stolen_cookies_for_many_accounts_are_capped_per_ip(env: Env) -> None:
    accounts = [(f"user{i}@example.test", make_user()) for i in range(100)]
    calls: list[dict[str, object]] = []
    for i in range(150):
        email, user = accounts[i % 100]
        token = env.admission.issue_device_token(email=email, user=user)
        calls.append({"email": email, "device_token": token, "user": user, "client": client_ip(7)})

    admitted = await run_sequentially(env, calls)

    assert admitted == 70  # 20 device-path (login:ip_device) + 50 normal-path (login:ip)


async def test_owner_still_logs_in_after_a_thief_drains_the_device_allowance(env: Env) -> None:
    user = make_user()
    cookie = env.admission.issue_device_token(email=VICTIM, user=user)
    await run_sequentially(
        env,
        [{"device_token": cookie, "user": user, "client": client_ip(100 + i)} for i in range(5)],
    )

    outcome = await login(
        env, password=PASSWORD, device_token=cookie, user=user, client=client_ip(1)
    )

    assert outcome is LoginOutcome.VERIFIED  # fell back to the normal path


# ── Distributed attacks and shared networks ────────────────────


async def test_distributed_attack_without_cookies_is_capped_and_owner_keeps_access(
    env: Env,
) -> None:
    user = make_user()
    owner_cookie = env.admission.issue_device_token(email=VICTIM, user=user)

    admitted = await run_sequentially(
        env, [{"user": user, "client": client_ip(i)} for i in range(100)]
    )

    assert admitted == 15
    assert (
        await login(
            env, password=PASSWORD, device_token=owner_cookie, user=user, client=client_ip(200)
        )
        is LoginOutcome.VERIFIED
    )
    with pytest.raises(RateLimitedError):  # the owner on a new device must wait
        await login(env, password=PASSWORD, user=user, client=client_ip(201))


async def test_successful_logins_from_a_shared_ip_do_not_consume_it(env: Env) -> None:
    for i in range(100):
        email = f"colleague{i}@example.test"
        assert (
            await login(env, email, PASSWORD, user=make_user(), client=client_ip(1))
            is LoginOutcome.VERIFIED
        )

    assert await entries(env, NORMAL_RULES) == 0


async def test_attack_from_a_shared_ip_spares_users_with_a_device_cookie(env: Env) -> None:
    for i in range(50):
        await login(env, f"target{i}@example.test", client=client_ip(1))
    user = make_user()
    cookie = env.admission.issue_device_token(email=VICTIM, user=user)

    with pytest.raises(RateLimitedError):
        await login(env, password=PASSWORD, user=user, client=client_ip(1))
    assert (
        await login(env, password=PASSWORD, device_token=cookie, user=user, client=client_ip(1))
        is LoginOutcome.VERIFIED
    )


# ── Redis failures ─────────────────────────────────────────────


async def test_redis_down_at_admission_fails_closed_without_lookup(
    redis_client: Redis, redis_namespace: str
) -> None:
    down = Redis.from_url("redis://127.0.0.1:1/15", socket_connect_timeout=0.2)
    env = await build_env(
        redis_client, redis_namespace, limiter=RedisRateLimiter(down, timeout_s=0.5)
    )
    try:
        with pytest.raises(RateLimiterUnavailableError):
            await login(env, user=make_user())
    finally:
        env.hasher.close()
        await down.aclose()

    assert env.lookups == 0
    assert env.hasher.started == 0


async def test_redis_down_at_reroute_fails_closed_without_verification(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = make_user()
    stale = env.admission.issue_device_token(email=VICTIM, user=user)
    changed = UserCredentials(
        id=user.id,
        password_hash=make_user("new").password_hash,
        is_active=True,
        email_verified=True,
    )

    async def broken(**kwargs: object) -> object:
        raise RedisConnectionError("connection reset")

    monkeypatch.setattr(env.limiter, "_reroute", broken)

    with pytest.raises(RateLimiterUnavailableError):
        await login(env, device_token=stale, user=changed)

    assert env.hasher.started == 0
    assert await env.rule_entries("login:email_device") == 0  # best-effort release succeeded


async def test_redis_down_at_settlement_does_not_change_the_result(
    env: Env, monkeypatch: pytest.MonkeyPatch, json_logs: LogReader
) -> None:
    async def broken(**kwargs: object) -> object:
        raise RedisConnectionError("connection reset")

    monkeypatch.setattr(env.limiter, "_release", broken)

    assert await login(env, password=PASSWORD, user=make_user()) is LoginOutcome.VERIFIED

    assert await env.rule_entries("login:email") == 1  # left to expire with its window
    assert [e["event"] for e in json_logs() if e["event"] == "rate_limit_release_failed"] == [
        "rate_limit_release_failed"
    ]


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
async def test_production_rejects_requests_without_a_reliable_ip(
    production_env: Env,
    monkeypatch: pytest.MonkeyPatch,
    json_logs: LogReader,
    reason: ClientIpUnavailable,
) -> None:
    redis_calls: list[str] = []
    for name in ("_reserve", "_reroute", "_release"):
        monkeypatch.setattr(
            production_env.limiter, name, lambda n=name, **kw: redis_calls.append(n)
        )

    for _ in range(3):
        with pytest.raises(ServiceUnavailableError) as error:
            await login(
                production_env,
                "Sentinel@Example.Test",
                user=make_user(),
                client=ClientAddress(None, reason),
            )
        assert type(error.value) is ServiceUnavailableError

    assert production_env.lookups == 0
    assert production_env.hasher.started == 0
    assert redis_calls == []
    logs = [e for e in json_logs() if e["event"] == "client_ip_unavailable"]
    assert len(logs) == 1  # throttled
    assert logs[0]["level"] == "error"
    assert (logs[0]["reason"], logs[0]["action"]) == (reason.value, "rejected")
    assert "sentinel" not in str(logs).lower()


async def test_production_admits_requests_through_the_trusted_proxy(production_env: Env) -> None:
    client = ClientAddress(IPv4Address("203.0.113.9"))

    assert (
        await login(production_env, user=make_user(), client=client) is LoginOutcome.WRONG_PASSWORD
    )

    assert production_env.lookups == 1
    assert production_env.hasher.started == 1
    assert await entries(production_env, NORMAL_RULES) == 3  # IP rules applied


async def test_development_without_a_proxy_uses_account_limits_only(env: Env) -> None:
    results = await asyncio.gather(
        *(login(env, f"user{i}@example.test") for i in range(500)), return_exceptions=True
    )

    assert await admitted_count(results) == 500  # no shared bucket
    assert set(await env.rule_names()) == {"login:email"}
    assert not any("unknown" in key for key in await env.all_keys())
    for _ in range(15):
        await login(env)
    with pytest.raises(RateLimitedError):
        await login(env)


async def test_development_with_a_bypassed_proxy_skips_ip_limits_with_a_warning(
    env: Env, json_logs: LogReader
) -> None:
    await login(env, client=ClientAddress(None, ClientIpUnavailable.BYPASSED_PROXY))

    logs = [e for e in json_logs() if e["event"] == "client_ip_unavailable"]
    assert [(e["level"], e["reason"], e["action"]) for e in logs] == [
        ("warning", "bypassed_proxy", "ip_limits_skipped")
    ]
    assert env.lookups == 1
    assert await entries(env, ("login:ip", "login:email_ip")) == 0


async def test_development_without_a_proxy_logs_nothing_per_request(
    env: Env, json_logs: LogReader
) -> None:
    await login(env)

    assert not [e for e in json_logs() if e["event"] == "client_ip_unavailable"]


class _RejectingExecutor:
    def submit(self, *args: object, **kwargs: object) -> object:
        raise RuntimeError("executor rejected the work")


async def test_failed_verification_submission_is_released_not_counted(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(env.hasher, "_executor", _RejectingExecutor())

    with pytest.raises(RuntimeError, match="executor rejected the work"):
        await login(env, user=make_user(), client=client_ip(1))

    assert env.hasher.started == 0
    assert await entries(env, NORMAL_RULES) == 0


# ── Settlement can only be released by a verified, open attempt ──


@pytest.mark.parametrize(
    ("password", "account", "expected"),
    [
        (WRONG, "active", LoginOutcome.WRONG_PASSWORD),
        (WRONG, "unknown", LoginOutcome.UNKNOWN_EMAIL),
        (PASSWORD, "inactive", LoginOutcome.INACTIVE_ACCOUNT),
    ],
    ids=["wrong-password", "unknown-email", "inactive-account"],
)
async def test_unsuccessful_attempts_cannot_release_their_reservation(
    env: Env, password: str, account: str, expected: LoginOutcome
) -> None:
    user = None if account == "unknown" else make_user(active=account == "active")

    async with env.admission.login(email=VICTIM, client=client_ip(1), device_token=None) as a:
        confirmed = await a.confirm(user)
        assert (await confirmed.verify(password)).outcome is expected
        with pytest.raises(RuntimeError, match="verified password"):
            confirmed.session_issued()

    assert await entries(env, NORMAL_RULES) == 3  # the failed guess still counts


async def test_session_cannot_be_issued_before_verification_completes(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocking = BlockingArgon2()  # its verify() returns False once released
    monkeypatch.setattr(env.hasher, "_argon2", blocking)

    async with env.admission.login(email=VICTIM, client=NO_IP, device_token=None) as attempt:
        confirmed = await attempt.confirm(make_user())
        with pytest.raises(RuntimeError, match="verified password"):
            confirmed.session_issued()  # before verification
        verifying = asyncio.create_task(confirmed.verify(PASSWORD))
        await wait_until(lambda: blocking.running == 1)
        with pytest.raises(RuntimeError, match="verified password"):
            confirmed.session_issued()  # while the outcome is still unknown
        blocking.release.set()
        assert (await verifying).outcome is LoginOutcome.WRONG_PASSWORD

    assert await env.rule_entries("login:email") == 1


async def test_repeated_session_issuance_is_rejected_and_settles_once(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    releases: list[object] = []
    original = env.limiter.release

    async def counting_release(reservation: object) -> None:
        releases.append(reservation)
        await original(reservation)  # type: ignore[arg-type]

    monkeypatch.setattr(env.limiter, "release", counting_release)

    async with env.admission.login(email=VICTIM, client=NO_IP, device_token=None) as attempt:
        confirmed = await attempt.confirm(make_user())
        assert (await confirmed.verify(PASSWORD)).outcome is LoginOutcome.VERIFIED
        confirmed.session_issued()
        with pytest.raises(RuntimeError, match="once per attempt"):
            confirmed.session_issued()

    assert len(releases) == 1
    assert await env.rule_entries("login:email") == 0


async def test_verified_attempt_without_a_session_stays_counted(env: Env) -> None:
    async with env.admission.login(email=VICTIM, client=NO_IP, device_token=None) as attempt:
        confirmed = await attempt.confirm(make_user())
        assert (await confirmed.verify(PASSWORD)).outcome is LoginOutcome.VERIFIED
        # e.g. the session insert failed: session_issued() is never called

    assert await env.rule_entries("login:email") == 1


async def test_no_stage_runs_after_settlement(env: Env) -> None:
    user = make_user()
    async with env.admission.login(email=VICTIM, client=NO_IP, device_token=None) as first:
        held = await first.confirm(user)  # leaves the block without verifying: released
    async with env.admission.login(email=VICTIM, client=NO_IP, device_token=None) as second:
        pass
    async with env.admission.login(email=VICTIM, client=NO_IP, device_token=None) as third:
        verified = await third.confirm(user)
        assert (await verified.verify(PASSWORD)).outcome is LoginOutcome.VERIFIED
    started = env.hasher.started

    with pytest.raises(RuntimeError, match="already settled"):
        await held.verify(WRONG)  # would be a guess with no reservation behind it
    with pytest.raises(RuntimeError, match="already settled"):
        await second.confirm(user)
    with pytest.raises(RuntimeError, match="already settled"):
        verified.session_issued()

    assert env.hasher.started == started  # no Argon2 work outside a reservation
    assert await env.rule_entries("login:email") == 1  # only the verified, sessionless attempt


# ── Dummy hash prepared before logins are accepted ─────────────


async def test_admission_requires_a_started_hasher(redis_client: Redis) -> None:
    hasher = CountingHasher(concurrency=2, queue_timeout_s=2, parameters=CHEAP)
    try:
        with pytest.raises(ValueError, match=r"hasher\.start\(\)"):
            AuthAdmission(
                environment=Environment.TEST,
                login_rules=LoginRules.from_settings(make_settings(Path("unused"))),
                registration_rules=RegistrationRules.from_settings(make_settings(Path("unused"))),
                verification_rules=VerificationRules.from_settings(make_settings(Path("unused"))),
                limiter=RedisRateLimiter(redis_client, timeout_s=2),
                rate_limit_keys=RateLimitKeys(SECURITY_KEYS.rate_limit),
                security_keys=SECURITY_KEYS,
                hasher=hasher,
            )
    finally:
        hasher.close()


async def test_first_unknown_email_login_does_no_extra_argon2_work(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = RecordingArgon2(env.hasher._argon2)
    monkeypatch.setattr(env.hasher, "_argon2", spy)

    assert await login(env, "nobody@example.test", client=NO_IP) is LoginOutcome.UNKNOWN_EMAIL
    unknown_email = [kind for kind, _ in spy.calls]
    spy.calls.clear()
    assert await login(env, VICTIM, user=make_user(), client=NO_IP) is LoginOutcome.WRONG_PASSWORD
    wrong_password = [kind for kind, _ in spy.calls]

    assert unknown_email == wrong_password == ["verify"]


# ── Per-IP limits: 20 device-path + 50 normal-path = 70 aggregate ──


async def test_ip_aggregate_reaches_70_when_the_normal_path_fills_first(env: Env) -> None:
    for i in range(50):  # attempts without device cookies fill login:ip
        await login(env, f"nocookie{i}@example.test", client=client_ip(7))
    with pytest.raises(RateLimitedError):
        await login(env, "one-more@example.test", client=client_ip(7))
    calls: list[dict[str, object]] = []
    for i in range(30):  # accounts whose (valid) device cookies are held on the same IP
        email, user = f"device{i}@example.test", make_user()
        token = env.admission.issue_device_token(email=email, user=user)
        calls.append({"email": email, "device_token": token, "user": user, "client": client_ip(7)})

    admitted = await run_sequentially(env, calls)

    assert admitted == 20  # login:ip_device; total for this IP: 50 + 20 = 70
    assert await env.rule_entries("login:ip") == 50
    assert await env.rule_entries("login:ip_device") == 20


async def test_forged_device_cookies_do_not_raise_the_ip_limit(env: Env) -> None:
    forged = "v1.1795003200.AAAAAAAAAAAAAAAAAAAAAA.AAAAAAAAAAAAAAAAAAAAAA." + "A" * 43
    calls = [
        {"email": f"target{i}@example.test", "device_token": forged, "client": client_ip(9)}
        for i in range(60)
    ]

    admitted = await run_sequentially(env, calls)

    assert admitted == 50  # invalid cookies take the normal path: login:ip only
    assert await env.rule_entries("login:ip_device") == 0
