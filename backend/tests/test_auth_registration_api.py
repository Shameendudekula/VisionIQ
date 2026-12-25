"""Registration, resend and email verification through the real API (PostgreSQL + Redis)."""

import asyncio
import time

import httpx
import pytest

from tests.auth_support import (
    DISPLAY_NAME,
    PASSWORD,
    AuthApp,
    issue_token,
    register,
    sign_up,
    sql,
    verify,
)
from tests.conftest import SAME_ORIGIN
from visioniq.core.security.opaque_tokens import generate_token
from visioniq.modules.identity import router as identity_router
from visioniq.modules.identity.schemas import GENERIC_ACCEPTED_MESSAGE

pytestmark = pytest.mark.integration

EMAIL = "ada@example.com"


async def resend(client: httpx.AsyncClient, email: str) -> httpx.Response:
    return await client.post(
        "/api/v1/auth/resend-verification", json={"email": email}, headers=SAME_ORIGIN
    )


def events(email: str) -> list[tuple[str, int]]:
    return [
        (row[0], row[1])
        for row in sql(
            "SELECT e.status, e.attempts FROM email_outbox e JOIN pending_registrations r "
            "ON r.id = e.registration_id WHERE r.email = :email ORDER BY e.created_at",
            email=email,
        )
    ]


def count(table: str) -> int:
    return int(sql(f"SELECT count(*) FROM {table}")[0][0])  # noqa: S608 - fixed table names


def comparable(response: httpx.Response) -> tuple[int, bytes, list[tuple[str, str]]]:
    headers = sorted(
        (k.lower(), v) for k, v in response.headers.items() if k.lower() != "x-request-id"
    )
    return response.status_code, response.content, headers


# ── Register and resend ───────────────────────────────────────


async def test_register_accepts_and_queues_one_email(auth_app: AuthApp) -> None:
    response = await register(auth_app.client, "  Ada@Example.COM ")

    assert response.status_code == 202
    assert response.json() == {"message": GENERIC_ACCEPTED_MESSAGE}
    assert response.headers["cache-control"] == "no-store"
    assert "set-cookie" not in response.headers
    assert sql("SELECT email FROM pending_registrations") == [(EMAIL,)]
    assert events(EMAIL) == [("pending", 0)]
    # Option B: nothing else exists yet — no account, no password, no token.
    assert count("users") == 0
    assert count("email_verification_tokens") == 0
    assert auth_app.hasher.started == 0


async def test_repeated_registration_merges_while_an_email_is_active(auth_app: AuthApp) -> None:
    for _ in range(3):
        assert (await register(auth_app.client, EMAIL)).status_code == 202
    assert events(EMAIL) == [("pending", 0)]


async def test_registration_after_the_cooldown_queues_a_new_email(auth_app: AuthApp) -> None:
    await register(auth_app.client, EMAIL)
    sql(
        "UPDATE email_outbox SET status = 'sent', sent_at = now() - interval '3 minutes', "
        "finished_at = now() - interval '3 minutes'"
    )
    await register(auth_app.client, EMAIL)
    assert events(EMAIL) == [("sent", 0), ("pending", 0)]


async def test_registration_within_the_cooldown_after_a_send_merges(auth_app: AuthApp) -> None:
    await register(auth_app.client, EMAIL)
    sql("UPDATE email_outbox SET status = 'sent', sent_at = now(), finished_at = now()")
    await register(auth_app.client, EMAIL)
    await resend(auth_app.client, EMAIL)
    assert events(EMAIL) == [("sent", 0)]


async def test_a_failed_email_can_be_replaced_immediately(auth_app: AuthApp) -> None:
    await register(auth_app.client, EMAIL)
    sql("UPDATE email_outbox SET status = 'failed', last_error = 'permanent', finished_at = now()")
    await resend(auth_app.client, EMAIL)
    assert events(EMAIL) == [("failed", 0), ("pending", 0)]


async def test_resend_for_an_unknown_address_creates_nothing(auth_app: AuthApp) -> None:
    response = await resend(auth_app.client, "nobody@example.com")
    assert response.status_code == 202
    assert count("pending_registrations") == 0
    assert count("email_outbox") == 0


async def test_resend_extends_the_registration(auth_app: AuthApp) -> None:
    await register(auth_app.client, EMAIL)
    sql(
        "UPDATE pending_registrations SET created_at = now() - interval '6 days', "
        "last_requested_at = now() - interval '6 days', expires_at = now() + interval '1 day'"
    )
    await resend(auth_app.client, EMAIL)
    (days,) = sql("SELECT extract(day FROM expires_at - now()) FROM pending_registrations")[0]
    assert int(days) == 6  # 7 days from now (minus seconds elapsed), not 1


async def test_existing_accounts_get_no_registration_and_no_email(auth_app: AuthApp) -> None:
    await sign_up(auth_app.client, EMAIL)
    outbox_before = count("email_outbox")
    for call in (register, resend):
        assert (await call(auth_app.client, EMAIL.upper())).status_code == 202
    assert count("pending_registrations") == 0
    assert count("email_outbox") == outbox_before


async def test_responses_are_identical_for_every_address_state(auth_app: AuthApp) -> None:
    await sign_up(auth_app.client, "verified@example.com")
    await register(auth_app.client, "pending@example.com")
    responses = [
        await register(auth_app.client, "verified@example.com"),
        await register(auth_app.client, "pending@example.com"),
        await register(auth_app.client, "unknown@example.com"),
        await resend(auth_app.client, "verified@example.com"),
        await resend(auth_app.client, "pending@example.com"),
        await resend(auth_app.client, "never-seen@example.com"),
    ]
    assert len({comparable(r)[0:2] for r in responses}) == 1
    assert len({tuple(comparable(r)[2]) for r in responses}) == 1


async def test_register_and_resend_take_at_least_300_ms(auth_app: AuthApp) -> None:
    for call, email in ((register, "new@example.com"), (resend, "unknown@example.com")):
        started = time.monotonic()
        response = await call(auth_app.client, email)
        assert response.status_code == 202
        assert time.monotonic() - started >= 0.3


async def test_the_minimum_response_time_holds_no_database_connection(
    auth_app: AuthApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Sample the pool exactly when the padded wait starts and ends. A fixed sleep before
    # sampling raced the handler: on a loaded host the commit could still be in progress.
    pool = auth_app.app.state.resources.engine.sync_engine.pool
    wait = identity_router._respond_no_sooner_than
    observed: list[tuple[int, int]] = []

    async def observe(started: float) -> None:
        before = pool.checkedout()
        await wait(started)
        observed.append((before, pool.checkedout()))

    monkeypatch.setattr(identity_router, "_respond_no_sooner_than", observe)
    started = time.monotonic()
    assert (await register(auth_app.client, EMAIL)).status_code == 202
    assert time.monotonic() - started >= identity_router.MINIMUM_RESPONSE_S
    assert count("pending_registrations") == 1  # the work really used the database
    assert observed == [(0, 0)]


@pytest.mark.parametrize("email", ["not-an-email", "a@b", "user@example.test", "ü@example.com"])
async def test_invalid_addresses_are_rejected_without_echo(auth_app: AuthApp, email: str) -> None:
    response = await register(auth_app.client, email)
    assert response.status_code == 422
    assert email not in response.text
    assert count("pending_registrations") == 0


async def test_registration_is_rate_limited_per_address(auth_app: AuthApp) -> None:
    for _ in range(3):
        assert (await register(auth_app.client, EMAIL)).status_code == 202
    blocked = await register(auth_app.client, EMAIL)
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) > 0
    assert blocked.json()["error"]["code"] == "rate_limited"


async def test_register_and_resend_share_the_daily_mail_cap(auth_app: AuthApp) -> None:
    for call in (register, register, register, resend, resend):
        assert (await call(auth_app.client, EMAIL)).status_code == 202
    assert (await resend(auth_app.client, EMAIL)).status_code == 429


async def test_register_requires_an_allowed_origin(auth_app: AuthApp) -> None:
    for headers in ({}, {"Origin": "https://evil.example"}, {"Origin": "null"}):
        response = await auth_app.client.post(
            "/api/v1/auth/register", json={"email": EMAIL}, headers=headers
        )
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "csrf_failed"
    assert count("pending_registrations") == 0


# ── Verify email ──────────────────────────────────────────────


async def test_verification_creates_the_account_and_consumes_the_registration(
    auth_app: AuthApp,
) -> None:
    await register(auth_app.client, EMAIL)
    token = issue_token(EMAIL)

    response = await verify(auth_app.client, token, display_name="  José  ")

    assert response.status_code == 201
    assert response.json() == {"status": "verified"}
    assert "set-cookie" not in response.headers  # P3: no automatic sign-in
    assert response.headers["cache-control"] == "no-store"
    [(email, name, password_hash, verified, active)] = sql(
        "SELECT email, display_name, password_hash, email_verified_at IS NOT NULL, is_active "
        "FROM users"
    )
    assert (email, name, verified, active) == (EMAIL, "José", True, True)
    assert password_hash.startswith("$argon2id$")
    assert PASSWORD not in password_hash
    assert sql("SELECT name FROM workspaces") == [("Personal",)]
    assert count("pending_registrations") == 0
    assert count("email_verification_tokens") == 0
    assert count("sessions") == 0
    # The event is kept, cancelled and unlinked: it holds no personal data.
    assert sql("SELECT status, registration_id FROM email_outbox") == [("cancelled", None)]


async def test_a_token_works_once(auth_app: AuthApp) -> None:
    await register(auth_app.client, EMAIL)
    token = issue_token(EMAIL)
    assert (await verify(auth_app.client, token)).status_code == 201
    replay = await verify(auth_app.client, token)
    assert replay.status_code == 400
    assert replay.json()["error"]["code"] == "verification_token_invalid"
    assert count("users") == 1


async def test_expired_tokens_are_reported_as_expired(auth_app: AuthApp) -> None:
    await register(auth_app.client, EMAIL)
    token = issue_token(EMAIL, expired=True)
    response = await verify(auth_app.client, token)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "verification_token_expired"
    assert count("users") == 0
    assert auth_app.hasher.started == 0  # rejected before any hashing


def expire_registration() -> None:
    """Move the registration's lifetime into the past (expires_at must stay after created_at)."""
    sql(
        "UPDATE pending_registrations SET created_at = now() - interval '8 days', "
        "last_requested_at = now() - interval '8 days', expires_at = now() - interval '1 minute'"
    )


async def test_a_valid_token_of_an_expired_registration_is_expired(auth_app: AuthApp) -> None:
    """Security review F8: the token itself is still valid (24 h), but its registration expired
    and housekeeping has not pruned it yet. Rejected before hashing, and nothing is consumed."""
    await register(auth_app.client, EMAIL)
    token = issue_token(EMAIL)
    expire_registration()

    response = await verify(auth_app.client, token)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "verification_token_expired"
    assert auth_app.hasher.started == 0
    assert (count("users"), count("workspaces")) == (0, 0)
    assert (count("pending_registrations"), count("email_verification_tokens")) == (1, 1)


async def test_a_registration_expiring_while_the_password_hashes_creates_no_account(
    auth_app: AuthApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The locked re-check after hashing sees the expiry that happened in between."""
    await register(auth_app.client, EMAIL)
    token = issue_token(EMAIL)
    hasher = auth_app.hasher
    original_hash = hasher.hash

    async def hash_then_expire(password: str, **kwargs: object) -> str:
        result = await original_hash(password, **kwargs)  # type: ignore[arg-type]
        expire_registration()
        return result

    monkeypatch.setattr(hasher, "hash", hash_then_expire)
    response = await verify(auth_app.client, token)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "verification_token_expired"
    assert (count("users"), count("workspaces")) == (0, 0)
    assert count("pending_registrations") == 1


@pytest.mark.parametrize("token", ["", "short", "A" * 43 + "=", generate_token().value])
async def test_malformed_and_unknown_tokens_are_invalid_without_hashing(
    auth_app: AuthApp, token: str
) -> None:
    response = await verify(auth_app.client, token)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "verification_token_invalid"
    assert auth_app.hasher.started == 0


async def test_sibling_tokens_both_work_until_one_is_used(auth_app: AuthApp) -> None:
    await register(auth_app.client, EMAIL)
    first, second = issue_token(EMAIL), issue_token(EMAIL)
    assert (await verify(auth_app.client, second)).status_code == 201
    assert (await verify(auth_app.client, first)).status_code == 400


async def test_policy_errors_do_not_consume_the_token(auth_app: AuthApp) -> None:
    await register(auth_app.client, EMAIL)
    token = issue_token(EMAIL)
    short = await verify(auth_app.client, token, password="too short")
    bidi = await verify(auth_app.client, token, display_name="evil‮name")
    assert (short.status_code, bidi.status_code) == (422, 422)
    assert "too short" not in short.text
    assert (await verify(auth_app.client, token)).status_code == 201


async def test_an_invisible_display_name_is_rejected_without_using_the_token(
    auth_app: AuthApp,
) -> None:
    """Security review F9: a name that renders as nothing is a 422, before any hashing."""
    await register(auth_app.client, EMAIL)
    token = issue_token(EMAIL)
    for invisible in ("\u200b", "\u3164", "\u200e\u0301", "\ufeff\u2060"):
        response = await verify(auth_app.client, token, display_name=invisible)
        assert response.status_code == 422
        [detail] = response.json()["error"]["details"]
        assert (detail["loc"], detail["type"]) == (
            ["body", "display_name"],
            "display_name_not_visible",
        )
    assert auth_app.hasher.started == 0
    assert count("users") == 0
    assert (await verify(auth_app.client, token)).status_code == 201


async def test_get_requests_never_consume_a_token(auth_app: AuthApp) -> None:
    """Link scanners issue GETs; verification is POST-only."""
    await register(auth_app.client, EMAIL)
    token = issue_token(EMAIL)
    scanned = await auth_app.client.get(f"/api/v1/auth/verify-email?token={token}")
    assert scanned.status_code == 405
    assert (await verify(auth_app.client, token)).status_code == 201


async def test_an_existing_account_is_never_overwritten(auth_app: AuthApp) -> None:
    await register(auth_app.client, EMAIL)
    token = issue_token(EMAIL)
    sql(
        "INSERT INTO users (id, email, password_hash, display_name, email_verified_at) VALUES "
        "(gen_random_uuid(), :e, '$argon2id$v=19$original', 'Owner', now())",
        e=EMAIL,
    )
    response = await verify(auth_app.client, token, password="attacker chosen password")
    assert response.status_code == 400
    assert sql("SELECT password_hash, display_name FROM users") == [
        ("$argon2id$v=19$original", "Owner")
    ]


async def test_concurrent_verifications_create_exactly_one_account(auth_app: AuthApp) -> None:
    await register(auth_app.client, EMAIL)
    first, second = issue_token(EMAIL), issue_token(EMAIL)
    responses = await asyncio.gather(
        verify(auth_app.client, first),
        verify(auth_app.client, second),
        verify(auth_app.client, first),
    )
    assert sorted(r.status_code for r in responses) == [201, 400, 400]
    assert count("users") == 1
    assert count("workspaces") == 1


async def test_verify_requires_an_allowed_origin(auth_app: AuthApp) -> None:
    await register(auth_app.client, EMAIL)
    token = issue_token(EMAIL)
    response = await auth_app.client.post(
        "/api/v1/auth/verify-email",
        json={"token": token, "password": PASSWORD, "display_name": DISPLAY_NAME},
    )
    assert response.status_code == 403
    assert (await verify(auth_app.client, token)).status_code == 201


async def test_auth_bodies_are_limited_to_16_kib(auth_app: AuthApp) -> None:
    padding = "x" * (16 * 1024)
    declared = await auth_app.client.post(
        "/api/v1/auth/register",
        content=b'{"email": "' + padding.encode() + b'"}',
        headers={**SAME_ORIGIN, "Content-Type": "application/json"},
    )

    async def chunks() -> object:
        yield b'{"email": "'
        for _ in range(17):
            yield b"x" * 1024
        yield b'"}'

    chunked = await auth_app.client.post(
        "/api/v1/auth/register",
        content=chunks(),  # type: ignore[arg-type]
        headers={**SAME_ORIGIN, "Content-Type": "application/json"},
    )
    for response in (declared, chunked):
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "payload_too_large"
        assert response.json()["error"]["request_id"]
    assert count("pending_registrations") == 0


async def test_a_body_of_exactly_16_kib_is_accepted_by_the_limit(auth_app: AuthApp) -> None:
    body = b'{"email": "ada@example.com"}'
    body += b" " * (16 * 1024 - len(body))
    response = await auth_app.client.post(
        "/api/v1/auth/register",
        content=body,
        headers={**SAME_ORIGIN, "Content-Type": "application/json"},
    )
    assert response.status_code == 202
