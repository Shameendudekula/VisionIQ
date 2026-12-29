"""Invitation-only registration and the deployment-wide email limits, through the real API
(PostgreSQL + Redis)."""

import time
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from redis.asyncio import Redis

from tests.auth_support import (
    AuthApp,
    issue_token,
    login,
    patch_auth_resources,
    register,
    sql,
    verify,
)
from tests.conftest import SAME_ORIGIN, make_settings, running_client
from visioniq.core.security.invites import issue_invite
from visioniq.main import create_app

pytestmark = pytest.mark.integration

SECRET = "invite-" + "k" * 33
INVITED = "reviewer@example.org"


async def _app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, namespace: str, **overrides: object
) -> AsyncIterator[AuthApp]:
    hashers = patch_auth_resources(monkeypatch, namespace)
    app = create_app(make_settings(tmp_path, email_backend="memory", **overrides))
    async with running_client(app) as client:
        for hasher in hashers:
            hasher.started = 0
        yield AuthApp(app=app, client=client, hashers=hashers)


@pytest.fixture
async def invite_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis_client: Redis,
    redis_namespace: str,
    clean_database: None,
) -> AsyncIterator[AuthApp]:
    async for app in _app(
        tmp_path,
        monkeypatch,
        redis_namespace,
        registration_invite_only=True,
        invite_secret=SECRET,
    ):
        yield app


async def post(client: httpx.AsyncClient, path: str, body: dict[str, str]) -> httpx.Response:
    return await client.post(f"/api/v1/auth/{path}", json=body, headers=SAME_ORIGIN)


def pending() -> list[str]:
    return [row[0] for row in sql("SELECT email FROM pending_registrations ORDER BY email")]


def emails_queued() -> int:
    return int(sql("SELECT count(*) FROM email_outbox")[0][0])


def code(response: httpx.Response) -> str:
    return str(response.json()["error"]["code"])


# ── invitation-only registration ──────────────────────────────


async def test_without_an_invitation_nothing_is_stored_or_sent(invite_app: AuthApp) -> None:
    started = time.monotonic()
    response = await register(invite_app.client, INVITED)
    assert response.status_code == 403
    assert code(response) == "invitation_required"
    assert time.monotonic() - started >= 0.3  # same minimum response time as accepted requests
    assert pending() == [] and emails_queued() == 0


async def test_a_valid_invitation_registers_verifies_and_signs_in(invite_app: AuthApp) -> None:
    invite = issue_invite(SECRET.encode(), INVITED, lifetime_s=3600)
    response = await post(invite_app.client, "register", {"email": INVITED, "invite": invite})
    assert response.status_code == 202, response.text
    assert pending() == [INVITED] and emails_queued() == 1
    assert (await verify(invite_app.client, issue_token(INVITED))).status_code == 201
    assert (await login(invite_app.client, INVITED)).status_code == 200


async def test_an_invitation_for_another_address_or_secret_is_refused(invite_app: AuthApp) -> None:
    for_other = issue_invite(SECRET.encode(), "other@example.org", lifetime_s=3600)
    other_secret = issue_invite(b"z" * 40, INVITED, lifetime_s=3600)
    for invite in (for_other, other_secret, "v1.forged"):
        response = await post(invite_app.client, "register", {"email": INVITED, "invite": invite})
        assert (response.status_code, code(response)) == (403, "invitation_invalid")
    assert pending() == [] and emails_queued() == 0


async def test_an_expired_invitation_is_refused(invite_app: AuthApp) -> None:
    invite = issue_invite(SECRET.encode(), INVITED, lifetime_s=60, now=time.time() - 120)
    response = await post(invite_app.client, "register", {"email": INVITED, "invite": invite})
    assert (response.status_code, code(response)) == (403, "invitation_expired")
    assert pending() == []


async def test_resend_and_password_reset_need_no_invitation(invite_app: AuthApp) -> None:
    invite = issue_invite(SECRET.encode(), INVITED, lifetime_s=3600)
    await post(invite_app.client, "register", {"email": INVITED, "invite": invite})
    assert (await verify(invite_app.client, issue_token(INVITED))).status_code == 201
    assert (
        await post(invite_app.client, "resend-verification", {"email": INVITED})
    ).status_code == (202)
    assert (await post(invite_app.client, "forgot", {"email": INVITED})).status_code == 202


async def test_open_registration_ignores_an_invitation_field(auth_app: AuthApp) -> None:
    response = await post(auth_app.client, "register", {"email": INVITED, "invite": "anything"})
    assert response.status_code == 202
    assert pending() == [INVITED]


# ── deployment-wide limits ────────────────────────────────────


@pytest.fixture
def limited(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis_client: Redis,
    redis_namespace: str,
    clean_database: None,
):  # type: ignore[no-untyped-def]
    def build(**overrides: object) -> AsyncIterator[AuthApp]:
        return _app(tmp_path, monkeypatch, redis_namespace, **overrides)

    return build


async def test_the_deployment_mail_limit_refuses_further_requests(limited) -> None:  # type: ignore[no-untyped-def]
    async for app in limited(rate_limit_mail_deployment="2/86400"):
        assert (await register(app.client, "a@example.org")).status_code == 202
        assert (await register(app.client, "b@example.org")).status_code == 202
        refused = await register(app.client, "c@example.org")
        assert (refused.status_code, code(refused)) == (429, "deployment_limit_reached")
        assert int(refused.headers["retry-after"]) > 0
        assert pending() == ["a@example.org", "b@example.org"]
        # Its per-address entries were released: after more refusals than register:email
        # allows (3 per hour), the deployment limit is still the reason, not the address's.
        for _ in range(4):
            assert code(await register(app.client, "c@example.org")) == "deployment_limit_reached"
        # Password-reset requests share the same allowance.
        forgot = await post(app.client, "forgot", {"email": "a@example.org"})
        assert code(forgot) == "deployment_limit_reached"


async def test_requests_blocked_per_address_do_not_use_the_deployment_allowance(limited) -> None:  # type: ignore[no-untyped-def]
    async for app in limited(
        rate_limit_register_email="1/3600", rate_limit_mail_deployment="3/86400"
    ):
        assert (await register(app.client, "a@example.org")).status_code == 202
        for _ in range(3):
            assert code(await register(app.client, "a@example.org")) == "rate_limited"
        assert (await register(app.client, "b@example.org")).status_code == 202
        assert (await register(app.client, "c@example.org")).status_code == 202
        assert code(await register(app.client, "d@example.org")) == "deployment_limit_reached"


async def test_the_registration_limit_counts_registrations_only(limited) -> None:  # type: ignore[no-untyped-def]
    async for app in limited(rate_limit_register_deployment="1/86400"):
        assert (await register(app.client, "a@example.org")).status_code == 202
        assert code(await register(app.client, "b@example.org")) == "deployment_limit_reached"
        resend = await post(app.client, "resend-verification", {"email": "a@example.org"})
        assert resend.status_code == 202


async def test_without_deployment_limits_nothing_changes(auth_app: AuthApp) -> None:
    for name in "abcdefgh":
        assert (await register(auth_app.client, f"{name}@example.org")).status_code == 202
