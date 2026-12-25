"""Auth failure modes and leakage: Redis or PostgreSQL down, login racing a password change, and
sentinel secrets absent from responses, logs and stored rows."""

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from tests.auth_support import (
    PASSWORD,
    AuthApp,
    csrf_headers,
    issue_token,
    login,
    patch_auth_resources,
    register,
    sign_up,
    sql,
    verify,
)
from tests.conftest import (
    JSON_LOGGING,
    SAME_ORIGIN,
    UNREACHABLE_DATABASE_URL,
    UNREACHABLE_REDIS_URL,
    LogReader,
    make_settings,
    running_client,
)
from visioniq.main import create_app

pytestmark = pytest.mark.integration

EMAIL = "linus@example.com"


@pytest.fixture
async def redis_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, redis_namespace: str, clean_database: None
) -> AsyncIterator[httpx.AsyncClient]:
    """The real database, but Redis unreachable (rate limits cannot be checked)."""
    patch_auth_resources(monkeypatch, redis_namespace)
    app = create_app(
        make_settings(tmp_path, redis_url=UNREACHABLE_REDIS_URL, rate_limit_timeout_s=0.2)
    )
    async with running_client(app) as client:
        yield client


async def test_redis_down_fails_closed_for_admission_endpoints(
    redis_down: httpx.AsyncClient,
) -> None:
    calls = [
        ("/api/v1/auth/register", {"email": EMAIL}),
        ("/api/v1/auth/resend-verification", {"email": EMAIL}),
        ("/api/v1/auth/login", {"email": EMAIL, "password": PASSWORD}),
    ]
    for path, body in calls:
        response = await redis_down.post(path, json=body, headers=SAME_ORIGIN)
        assert response.status_code == 503, path
        assert response.json()["error"]["code"] == "service_unavailable"
    assert sql("SELECT count(*) FROM pending_registrations") == [(0,)]


async def test_sessions_and_logout_keep_working_without_redis(
    auth_app: AuthApp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, redis_namespace: str
) -> None:
    await sign_up(auth_app.client, EMAIL)
    assert (await login(auth_app.client, EMAIL)).status_code == 200
    cookies = dict(auth_app.client.cookies)

    patch_auth_resources(monkeypatch, redis_namespace)
    app = create_app(make_settings(tmp_path, redis_url=UNREACHABLE_REDIS_URL))
    async with running_client(app) as client:
        for name, value in cookies.items():
            client.cookies.set(name, value, domain="testserver.local")
        assert (await client.get("/api/v1/auth/me")).status_code == 200
        response = await client.post("/api/v1/auth/logout", headers=csrf_headers(client))
        assert response.status_code == 204
    assert sql("SELECT revoked_at IS NOT NULL FROM sessions") == [(True,)]


async def test_database_down_is_503_without_details(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis_client: object,
    redis_namespace: str,
) -> None:
    patch_auth_resources(monkeypatch, redis_namespace)
    app = create_app(
        make_settings(tmp_path, database_url=UNREACHABLE_DATABASE_URL, database_connect_timeout_s=1)
    )
    async with running_client(app) as client:
        response = await login(client, EMAIL)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"
    assert "127.0.0.1" not in response.text


@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        ("text/plain", '{"email": "form-sentinel@example.com", "password": "x"}'),
        ("application/x-www-form-urlencoded", "email=form-sentinel%40example.com&password=x"),
        (
            "multipart/form-data; boundary=b",
            '--b\r\nContent-Disposition: form-data; name="email"\r\n\r\n'
            "form-sentinel@example.com\r\n--b--\r\n",
        ),
        ("application/json", '{"email": "form-sentinel@example.com", "password": '),  # truncated
        # A JSON body without any Content-Type (e.g. fetch() with an untyped Blob, which is a
        # CORS-simple request) is not parsed as JSON either.
        (None, '{"email": "form-sentinel@example.com", "password": "x"}'),
    ],
)
async def test_non_json_bodies_are_rejected_before_any_work(
    auth_app: AuthApp, content_type: str | None, body: str
) -> None:
    """Security review F8: what an HTML form or a CORS-simple request can send is a 422 that
    starts no work and never echoes the body. (The exact Origin check runs first and is what
    stops cross-site requests; this pins the second layer.)"""
    headers = dict(SAME_ORIGIN)
    if content_type is not None:
        headers["Content-Type"] = content_type
    for path in ("/api/v1/auth/register", "/api/v1/auth/login", "/api/v1/auth/verify-email"):
        response = await auth_app.client.post(path, content=body, headers=headers)
        assert response.request.headers.get("content-type") == content_type
        assert response.status_code == 422, (path, content_type)
        assert response.json()["error"]["code"] == "validation_error"
        assert "form-sentinel" not in response.text
    assert sql("SELECT count(*) FROM pending_registrations") == [(0,)]
    assert auth_app.hasher.started == 0


async def test_login_racing_a_password_change_creates_no_session(
    auth_app: AuthApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The password was verified against the old hash, then a change committed before the
    session write: the login must fail and write nothing."""
    await sign_up(auth_app.client, EMAIL)
    auth_app.client.cookies.clear()
    hasher = auth_app.hasher
    original_verify = hasher.verify

    async def verify_then_change(password_hash: str, password: str, **kwargs: object) -> bool:
        result = await original_verify(password_hash, password, **kwargs)  # type: ignore[arg-type]
        sql("UPDATE users SET password_hash = '$argon2id$v=19$changed-meanwhile'")
        return result

    monkeypatch.setattr(hasher, "verify", verify_then_change)
    response = await login(auth_app.client, EMAIL)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_credentials"
    assert "set-cookie" not in response.headers
    assert sql("SELECT count(*) FROM sessions") == [(0,)]
    assert sql("SELECT last_login_at FROM users") == [(None,)]


async def test_login_after_deactivation_during_verification_creates_no_session(
    auth_app: AuthApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    await sign_up(auth_app.client, EMAIL)
    auth_app.client.cookies.clear()
    hasher = auth_app.hasher
    original_verify = hasher.verify

    async def verify_then_disable(password_hash: str, password: str, **kwargs: object) -> bool:
        result = await original_verify(password_hash, password, **kwargs)  # type: ignore[arg-type]
        sql("UPDATE users SET is_active = false")
        return result

    monkeypatch.setattr(hasher, "verify", verify_then_disable)
    assert (await login(auth_app.client, EMAIL)).status_code == 401
    assert sql("SELECT count(*) FROM sessions") == [(0,)]


async def test_secrets_never_reach_responses_logs_or_stored_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis_client: object,
    redis_namespace: str,
    clean_database: None,
    json_logs: LogReader,
) -> None:
    email = "sentinel-address@example.com"
    password = "sentinel-password-0123456789"
    new_password = "sentinel-new-password-987654"
    patch_auth_resources(monkeypatch, redis_namespace)
    app = create_app(make_settings(tmp_path, email_backend="memory", **JSON_LOGGING))
    responses: list[httpx.Response] = []
    async with running_client(app) as client:
        responses.append(await register(client, email))
        token = issue_token(email)
        responses.append(await verify(client, token, password=password))
        responses.append(await verify(client, token, password=password))  # replay
        responses.append(await login(client, email, "sentinel-wrong-password-000"))
        responses.append(await login(client, email, password))
        session_cookie = client.cookies["viq_session"]
        csrf_cookie = client.cookies["viq_csrf"]
        responses.append(
            await client.post(
                "/api/v1/auth/password",
                json={"current_password": password, "new_password": new_password},
                headers=csrf_headers(client),
            )
        )
        responses.append(await client.get("/api/v1/auth/me"))
    logs = repr(json_logs())

    secrets = [
        password,
        new_password,
        "sentinel-wrong-password-000",
        token,
        session_cookie,
        csrf_cookie,
        email,
        "sentinel-address",
    ]
    for secret in secrets:
        assert secret not in logs, secret
    for response in responses:
        body = response.text
        for secret in (password, new_password, token, session_cookie):
            assert secret not in body
    # Stored rows: hashes only.
    stored = repr(sql("SELECT * FROM users")) + repr(sql("SELECT * FROM sessions"))
    stored += repr(sql("SELECT * FROM email_outbox")) + repr(sql("SELECT * FROM workspaces"))
    for secret in (password, new_password, token, session_cookie):
        assert secret not in stored
    assert "/me" in logs  # the access log ran, so the check above is meaningful
