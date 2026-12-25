"""Phase 2.3 admission: register/resend counting, verify-email, password change, and the
unverified-account login outcome. Real Redis (DB 15), cheap Argon2, no database."""

import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from tests.admission_support import (
    NO_IP,
    PASSWORD,
    BlockingArgon2,
    Env,
    build_env,
    client_ip,
    make_user,
)
from tests.conftest import make_production_settings
from visioniq.core.config import Environment
from visioniq.core.errors import RateLimitedError, ServiceUnavailableError
from visioniq.core.security.passwords import HashingCapacityError
from visioniq.core.security.rate_limit import RateLimiterUnavailableError
from visioniq.modules.identity.admission import EmailRequestKind, LoginOutcome, UserCredentials

pytestmark = pytest.mark.integration

EMAIL = "someone@example.com"
NEW_PASSWORD = "a brand new passphrase 2026"


@pytest.fixture
async def env(redis_client: Redis, redis_namespace: str) -> AsyncIterator[Env]:
    environment = await build_env(redis_client, redis_namespace)
    yield environment
    environment.hasher.close()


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


# ── Register and resend ───────────────────────────────────────


async def test_register_counts_address_mail_and_ip(env: Env) -> None:
    await env.admission.admit_email_request(
        EmailRequestKind.REGISTER, email=EMAIL, client=client_ip(1)
    )
    assert await env.rule_entries("register:email") == 1
    assert await env.rule_entries("register:ip") == 1
    assert await env.rule_entries("mail:email") == 1
    assert await env.rule_entries("resend:email") == 0


async def test_resend_counts_its_own_rules_and_the_shared_mail_rule(env: Env) -> None:
    await env.admission.admit_email_request(
        EmailRequestKind.RESEND, email=EMAIL, client=client_ip(1)
    )
    assert await env.rule_entries("resend:email") == 1
    assert await env.rule_entries("resend:ip") == 1
    assert await env.rule_entries("mail:email") == 1
    assert await env.rule_entries("register:email") == 0


async def test_register_allows_three_per_address_per_hour(env: Env) -> None:
    for n in range(3):
        await env.admission.admit_email_request(
            EmailRequestKind.REGISTER, email=EMAIL, client=client_ip(n)
        )
    with pytest.raises(RateLimitedError) as info:
        await env.admission.admit_email_request(
            EmailRequestKind.REGISTER, email=EMAIL.upper(), client=client_ip(9)
        )
    assert info.value.retry_after_s > 0
    # All or nothing: the refused request reserved nothing.
    assert await env.rule_entries("mail:email") == 3


async def test_register_and_resend_share_five_emails_per_address_per_day(env: Env) -> None:
    kinds = [EmailRequestKind.REGISTER] * 3 + [EmailRequestKind.RESEND] * 2
    for n, kind in enumerate(kinds):
        await env.admission.admit_email_request(kind, email=EMAIL, client=client_ip(n))
    with pytest.raises(RateLimitedError):
        await env.admission.admit_email_request(
            EmailRequestKind.RESEND, email=EMAIL, client=client_ip(8)
        )


async def test_resend_allows_ten_per_ip_per_hour(env: Env) -> None:
    for n in range(10):
        await env.admission.admit_email_request(
            EmailRequestKind.RESEND, email=f"user{n}@example.com", client=client_ip(1)
        )
    with pytest.raises(RateLimitedError):
        await env.admission.admit_email_request(
            EmailRequestKind.RESEND, email="other@example.com", client=client_ip(1)
        )


async def test_email_requests_without_an_ip_count_per_address_in_development(env: Env) -> None:
    await env.admission.admit_email_request(EmailRequestKind.REGISTER, email=EMAIL, client=NO_IP)
    assert await env.rule_entries("register:email") == 1
    assert await env.rule_entries("register:ip") == 0


async def test_email_requests_need_a_reliable_ip_in_production(production_env: Env) -> None:
    with pytest.raises(ServiceUnavailableError):
        await production_env.admission.admit_email_request(
            EmailRequestKind.REGISTER, email=EMAIL, client=NO_IP
        )
    assert await production_env.all_keys() == []


async def test_email_requests_fail_closed_when_redis_is_down(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(**_: object) -> object:
        raise RedisConnectionError("connection reset")

    monkeypatch.setattr(env.limiter, "_reserve", broken)
    with pytest.raises(RateLimiterUnavailableError):
        await env.admission.admit_email_request(
            EmailRequestKind.RESEND, email=EMAIL, client=client_ip(1)
        )


# ── Verify email ──────────────────────────────────────────────


async def test_every_verification_counts_per_ip(env: Env) -> None:
    for _ in range(20):
        async with env.admission.verification(client=client_ip(1)):
            pass  # e.g. an invalid token: still counted
    with pytest.raises(RateLimitedError):
        async with env.admission.verification(client=client_ip(1)):
            pass
    assert await env.rule_entries("verify:ip") == 20
    assert env.hasher.started == 0


async def test_verification_hashes_inside_the_block_only(env: Env) -> None:
    async with env.admission.verification(client=client_ip(1)) as attempt:
        password_hash = await attempt.hash_password(NEW_PASSWORD)
    assert password_hash.startswith("$argon2id$")
    assert env.hasher.started == 1
    with pytest.raises(RuntimeError, match="already settled"):
        await attempt.hash_password(NEW_PASSWORD)
    assert env.hasher.started == 1


async def test_verification_without_an_ip_is_not_limited_in_development(env: Env) -> None:
    async with env.admission.verification(client=NO_IP):
        pass
    assert await env.all_keys() == []


async def test_verification_needs_a_reliable_ip_in_production(production_env: Env) -> None:
    with pytest.raises(ServiceUnavailableError):
        async with production_env.admission.verification(client=NO_IP):
            pass


# ── Password change ───────────────────────────────────────────


async def test_wrong_current_passwords_are_counted(env: Env) -> None:
    user = make_user()
    for _ in range(5):
        async with env.admission.password_change(user_id=user.id) as attempt:
            assert not await attempt.verify_current(user.password_hash, "wrong password")
    started = env.hasher.started
    with pytest.raises(RateLimitedError):
        async with env.admission.password_change(user_id=user.id):
            pass
    assert env.hasher.started == started  # the 6th attempt did no Argon2 work


async def test_a_successful_change_releases_its_entry(env: Env) -> None:
    user = make_user()
    async with env.admission.password_change(user_id=user.id) as attempt:
        assert await attempt.verify_current(user.password_hash, PASSWORD)
        assert (await attempt.hash_new(NEW_PASSWORD)).startswith("$argon2id$")
        attempt.succeeded()
    assert await env.rule_entries("password:user") == 0


async def test_a_verified_change_that_does_not_complete_stays_counted(env: Env) -> None:
    user = make_user()
    async with env.admission.password_change(user_id=user.id) as attempt:
        assert await attempt.verify_current(user.password_hash, PASSWORD)
        # e.g. the commit lost a race: succeeded() is never called
    assert await env.rule_entries("password:user") == 1


async def test_an_attempt_that_never_verified_is_released(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = make_user()
    blocking = BlockingArgon2()
    monkeypatch.setattr(env.hasher, "_argon2", blocking)
    monkeypatch.setattr(env.hasher, "_queue_timeout_s", 0.05)
    monkeypatch.setattr(env.hasher, "_slots", type(env.hasher._slots)(0))  # no slot is free
    with pytest.raises(HashingCapacityError):
        async with env.admission.password_change(user_id=user.id) as attempt:
            await attempt.verify_current(user.password_hash, PASSWORD)
    assert await env.rule_entries("password:user") == 0


async def test_password_change_order_is_enforced(env: Env) -> None:
    user = make_user()
    async with env.admission.password_change(user_id=user.id) as attempt:
        with pytest.raises(RuntimeError, match="verified first"):
            await attempt.hash_new(NEW_PASSWORD)
        with pytest.raises(RuntimeError, match="only a verified attempt"):
            attempt.succeeded()
        assert not await attempt.verify_current(user.password_hash, "wrong password")
        with pytest.raises(RuntimeError, match="once"):
            await attempt.verify_current(user.password_hash, PASSWORD)
        with pytest.raises(RuntimeError, match="only a verified attempt"):
            attempt.succeeded()
    with pytest.raises(RuntimeError, match="already settled"):
        await attempt.hash_new(NEW_PASSWORD)
    assert await env.rule_entries("password:user") == 1


async def test_password_change_needs_no_client_ip_in_production(production_env: Env) -> None:
    user = make_user()
    async with production_env.admission.password_change(user_id=user.id) as attempt:
        assert await attempt.verify_current(user.password_hash, PASSWORD)
        attempt.succeeded()


async def test_password_change_is_keyed_per_user(env: Env) -> None:
    first, second = make_user(), make_user()
    for _ in range(5):
        async with env.admission.password_change(user_id=first.id) as attempt:
            await attempt.verify_current(first.password_hash, "wrong password")
    async with env.admission.password_change(user_id=second.id) as attempt:
        assert await attempt.verify_current(second.password_hash, PASSWORD)


# ── Login: unverified accounts ────────────────────────────────


async def test_unverified_accounts_get_their_own_outcome_after_the_password(env: Env) -> None:
    verified = make_user()
    unverified = UserCredentials(
        id=uuid.uuid4(),
        password_hash=verified.password_hash,
        is_active=True,
        email_verified=False,
    )
    async with env.admission.login(email=EMAIL, client=client_ip(1), device_token=None) as attempt:
        confirmed = await attempt.confirm(unverified)
        result = await confirmed.verify(PASSWORD)
        assert result.outcome is LoginOutcome.UNVERIFIED_ACCOUNT
        with pytest.raises(RuntimeError, match="verified password"):
            confirmed.session_issued()
    assert env.hasher.started == 1  # the same Argon2 work as any other failure
    assert await env.rule_entries("login:email") == 1  # counted like a wrong password


async def test_wrong_password_for_an_unverified_account_is_a_wrong_password(env: Env) -> None:
    unverified = UserCredentials(
        id=uuid.uuid4(),
        password_hash=make_user().password_hash,
        is_active=True,
        email_verified=False,
    )
    async with env.admission.login(email=EMAIL, client=client_ip(1), device_token=None) as attempt:
        confirmed = await attempt.confirm(unverified)
        assert (await confirmed.verify("wrong")).outcome is LoginOutcome.WRONG_PASSWORD
