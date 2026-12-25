"""The auth API with production settings, end to end over HTTP (security review F5).

The rest of the auth suite runs with test settings: no trusted proxy (so no IP limits) and
unprefixed, non-Secure cookies. Here the real app runs with ``Environment.PRODUCTION``, a trusted
proxy and an https origin, behind an in-process "proxy": every request's connection address is
the proxy's (the ASGI ``client``), and the client address travels in ``X-Forwarded-For``, exactly
as from Caddy in deployment. It checks that the wiring the unit tests cannot see is in place:

- production cookies: ``__Host-`` names, ``Secure``, ``Path=/``, no ``Domain``; unprefixed
  cookies are ignored;
- the client address is taken from the trusted proxy's ``X-Forwarded-For`` only, recorded on
  the session, and IP rate limits apply per forwarded client (IPv6 per /64);
- without a reliable client address, register, resend, verify and login are refused (503)
  before any Redis, database or hashing work;
- the development origin is refused and the API documentation is disabled.

Runs on ``visioniq_test`` and Redis DB 15, like the other auth API tests.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from redis.asyncio import Redis

from tests.admission_support import CountingHasher
from tests.auth_support import PASSWORD, issue_token, patch_auth_resources, sql
from tests.conftest import (
    ALLOWED_ORIGIN,
    JSON_LOGGING,
    PRODUCTION_OVERRIDES,
    TEST_TRUSTED_PROXY,
    LogReader,
    make_production_settings,
)
from visioniq.core.config import Environment, RateLimitSpec
from visioniq.main import create_app

pytestmark = pytest.mark.integration

PRODUCTION_ORIGIN = PRODUCTION_OVERRIDES["cors_origins"][0]  # type: ignore[index]
CLIENT_IP = "198.51.100.23"
OTHER_CLIENT_IP = "198.51.100.99"
OUTSIDER = "192.0.2.50"  # a peer that is not the trusted proxy
EMAIL = "production-user@example.com"
PREFIXED = ("__Host-viq_session", "__Host-viq_csrf", "__Host-viq_device")


@dataclass
class ProductionApp:
    app: FastAPI
    hashers: list[CountingHasher]
    redis: Redis
    namespace: str

    @property
    def hasher(self) -> CountingHasher:
        return self.hashers[-1]

    @asynccontextmanager
    async def client(self, peer: str = TEST_TRUSTED_PROXY) -> AsyncIterator[httpx.AsyncClient]:
        """A browser whose connections arrive from ``peer`` (by default, the trusted proxy).
        https, so the cookie jar returns Secure cookies as a browser would."""
        transport = httpx.ASGITransport(app=self.app, client=(peer, 50_000))
        async with httpx.AsyncClient(transport=transport, base_url="https://testserver") as client:
            yield client

    async def rate_limit_keys(self) -> list[bytes]:
        return [key async for key in self.redis.scan_iter(match=f"{self.namespace}:*")]


@asynccontextmanager
async def production_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis: Redis,
    namespace: str,
    **overrides: object,
) -> AsyncIterator[ProductionApp]:
    hashers = patch_auth_resources(monkeypatch, namespace)
    settings = make_production_settings(tmp_path, **overrides)
    assert settings.environment is Environment.PRODUCTION
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        for hasher in hashers:
            hasher.started = 0  # count only the test's work, not the startup dummy hash
        yield ProductionApp(app=app, hashers=hashers, redis=redis, namespace=namespace)


@pytest.fixture
async def production(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis_client: Redis,
    redis_namespace: str,
    clean_database: None,
) -> AsyncIterator[ProductionApp]:
    async with production_app(tmp_path, monkeypatch, redis_client, redis_namespace) as running:
        yield running


def headers(forwarded_for: str | None = CLIENT_IP, **extra: str) -> dict[str, str]:
    values = {"Origin": PRODUCTION_ORIGIN, **extra}
    if forwarded_for is not None:
        values["X-Forwarded-For"] = forwarded_for
    return values


async def post(
    client: httpx.AsyncClient,
    path: str,
    body: dict[str, str],
    *,
    forwarded_for: str | None = CLIENT_IP,
    **extra: str,
) -> httpx.Response:
    return await client.post(
        f"/api/v1/auth/{path}", json=body, headers=headers(forwarded_for, **extra)
    )


async def sign_up(client: httpx.AsyncClient, email: str = EMAIL) -> None:
    assert (await post(client, "register", {"email": email})).status_code == 202
    verified = await post(
        client,
        "verify-email",
        {"token": issue_token(email), "password": PASSWORD, "display_name": "Prod User"},
    )
    assert verified.status_code == 201


async def login(
    client: httpx.AsyncClient, email: str = EMAIL, *, forwarded_for: str | None = CLIENT_IP
) -> httpx.Response:
    return await post(
        client, "login", {"email": email, "password": PASSWORD}, forwarded_for=forwarded_for
    )


def set_cookies(response: httpx.Response) -> dict[str, str]:
    return {header.split("=", 1)[0]: header for header in response.headers.get_list("set-cookie")}


def csrf(client: httpx.AsyncClient) -> dict[str, str]:
    return headers(**{"X-CSRF-Token": client.cookies.get("__Host-viq_csrf") or ""})


# ── Cookies ───────────────────────────────────────────────────


async def test_login_sets_host_prefixed_secure_cookies(production: ProductionApp) -> None:
    async with production.client() as client:
        await sign_up(client)
        response = await login(client)

    assert response.status_code == 200
    # Control for the "before any work" tests: through the proxy, limits are recorded.
    assert await production.rate_limit_keys() != []
    assert production.hasher.started > 0
    cookies = set_cookies(response)
    assert set(cookies) == set(PREFIXED)
    for name, header in cookies.items():
        attributes = [part.strip().lower() for part in header.split(";")[1:]]
        assert "secure" in attributes, name
        assert "path=/" in attributes, name
        assert not any(part.startswith("domain") for part in attributes), name
    assert "HttpOnly" in cookies["__Host-viq_session"]
    assert "SameSite=lax" in cookies["__Host-viq_session"]
    assert "HttpOnly" not in cookies["__Host-viq_csrf"]  # read by the frontend
    assert "HttpOnly" in cookies["__Host-viq_device"]
    assert "SameSite=strict" in cookies["__Host-viq_device"]


async def test_the_production_session_works_end_to_end(production: ProductionApp) -> None:
    async with production.client() as client:
        await sign_up(client)
        assert (await login(client)).status_code == 200

        assert (await client.get("/api/v1/auth/me", headers=headers())).status_code == 200
        patched = await client.patch(
            "/api/v1/auth/me", json={"display_name": "Renamed"}, headers=csrf(client)
        )
        assert patched.status_code == 200
        assert patched.json()["user"]["display_name"] == "Renamed"
        without_token = await client.patch(
            "/api/v1/auth/me", json={"display_name": "Nope"}, headers=headers()
        )
        assert without_token.status_code == 403

        logout = await client.post("/api/v1/auth/logout", headers=csrf(client))
        assert logout.status_code == 204
        cleared = set_cookies(logout)
        assert set(cleared) == {"__Host-viq_session", "__Host-viq_csrf"}
        for header in cleared.values():
            assert "Secure" in header
            assert "Max-Age=0" in header
        assert (await client.get("/api/v1/auth/me", headers=headers())).status_code == 401


async def test_unprefixed_cookies_are_ignored_in_production(production: ProductionApp) -> None:
    """A sibling subdomain can set ``viq_session`` but never ``__Host-viq_session``."""
    async with production.client() as client:
        await sign_up(client)
        assert (await login(client)).status_code == 200
        session = client.cookies["__Host-viq_session"]
        client.cookies.clear()
        client.cookies.set("viq_session", session, domain="testserver.local")

        response = await client.get("/api/v1/auth/me", headers=headers())

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthenticated"


# ── Client addresses ──────────────────────────────────────────


@pytest.mark.parametrize(
    "forwarded_for",
    [
        CLIENT_IP,
        f"203.0.113.250, {CLIENT_IP}",  # left of the proxy's entry: client-controlled, ignored
        f"{CLIENT_IP}, {TEST_TRUSTED_PROXY}",  # the trusted proxy's own hop is skipped
    ],
)
async def test_the_session_records_the_forwarded_client_address(
    production: ProductionApp, forwarded_for: str
) -> None:
    async with production.client() as client:
        await sign_up(client)
        assert (await login(client, forwarded_for=forwarded_for)).status_code == 200
    assert [str(row[0]) for row in sql("SELECT host(ip_address) FROM sessions")] == [CLIENT_IP]


async def test_requests_that_bypass_the_proxy_are_refused_before_any_work(
    production: ProductionApp,
) -> None:
    """The connection does not come from the trusted proxy: X-Forwarded-For is not trusted and
    the peer is not a client address. 503 before Redis, the database or Argon2 is touched."""
    async with production.client(peer=OUTSIDER) as client:
        calls = [
            ("register", {"email": EMAIL}),
            ("resend-verification", {"email": EMAIL}),
            ("verify-email", {"token": "A" * 43, "password": PASSWORD, "display_name": "X"}),
            ("login", {"email": EMAIL, "password": PASSWORD}),
        ]
        for path, body in calls:
            response = await post(client, path, body)
            assert response.status_code == 503, path
            assert response.json()["error"]["code"] == "service_unavailable"
            for address in (OUTSIDER, CLIENT_IP, TEST_TRUSTED_PROXY):
                assert address not in response.text

    assert await production.rate_limit_keys() == []
    assert sql("SELECT count(*) FROM pending_registrations") == [(0,)]
    assert production.hasher.started == 0


@pytest.mark.parametrize(
    "forwarded_for",
    [
        None,  # the proxy sent no X-Forwarded-For
        "not-an-address",
        f"{CLIENT_IP}, garbage",  # the rightmost entry is invalid: never fall back to the left
        "0.0.0.0",  # noqa: S104 - an unspecified forwarded address, not a bind
        TEST_TRUSTED_PROXY,  # only the proxy itself: no client address left
        ", ".join([CLIENT_IP] * 21),  # more entries than allowed
        "1" * 1025,  # longer than allowed
    ],
)
async def test_an_unusable_forwarded_header_is_refused_before_any_work(
    production: ProductionApp, forwarded_for: str | None
) -> None:
    async with production.client() as client:
        for path, body in (
            ("register", {"email": EMAIL}),
            ("login", {"email": EMAIL, "password": PASSWORD}),
        ):
            response = await post(client, path, body, forwarded_for=forwarded_for)
            assert response.status_code == 503, path
    assert await production.rate_limit_keys() == []
    assert sql("SELECT count(*) FROM pending_registrations") == [(0,)]
    assert production.hasher.started == 0


async def test_a_refused_request_is_logged_by_reason_without_addresses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis_client: Redis,
    redis_namespace: str,
    clean_database: None,
    json_logs: LogReader,
) -> None:
    async with (
        production_app(
            tmp_path, monkeypatch, redis_client, redis_namespace, **JSON_LOGGING
        ) as running,
        running.client(peer=OUTSIDER) as client,
    ):
        for _ in range(3):
            assert (await login(client)).status_code == 503
    logs = json_logs()
    refused = [line for line in logs if line.get("event") == "client_ip_unavailable"]
    assert len(refused) == 1  # throttled: one line per reason per minute
    assert (refused[0]["reason"], refused[0]["action"]) == ("bypassed_proxy", "rejected")
    rendered = repr(logs)
    for address in (OUTSIDER, CLIENT_IP):
        assert address not in rendered
    assert "/api/v1/auth/login" in rendered  # the access log ran, so the check is meaningful


# ── IP rate limits ────────────────────────────────────────────


async def test_registration_ip_limits_apply_per_forwarded_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis_client: Redis,
    redis_namespace: str,
    clean_database: None,
) -> None:
    async with (
        production_app(
            tmp_path,
            monkeypatch,
            redis_client,
            redis_namespace,
            rate_limit_register_ip=RateLimitSpec(limit=2, window_s=3600),
        ) as running,
        running.client() as client,
    ):

        async def register(email: str, forwarded_for: str) -> int:
            response = await post(client, "register", {"email": email}, forwarded_for=forwarded_for)
            return response.status_code

        assert await register("a1@example.com", CLIENT_IP) == 202
        assert await register("a2@example.com", CLIENT_IP) == 202
        blocked = await post(client, "register", {"email": "a3@example.com"})
        assert blocked.status_code == 429
        assert int(blocked.headers["retry-after"]) > 0
        # Another client behind the same proxy has its own allowance.
        assert await register("b1@example.com", OTHER_CLIENT_IP) == 202
        # IPv6 clients share an allowance per /64.
        assert await register("v1@example.com", "2001:db8:1:1::1") == 202
        assert await register("v2@example.com", "2001:db8:1:1::2") == 202
        assert await register("v3@example.com", "2001:db8:1:1:ffff::3") == 429
        assert await register("v4@example.com", "2001:db8:1:2::1") == 202

    registered = {str(row[0]) for row in sql("SELECT email FROM pending_registrations")}
    assert registered == {
        "a1@example.com",
        "a2@example.com",
        "b1@example.com",
        "v1@example.com",
        "v2@example.com",
        "v4@example.com",
    }


async def test_login_ip_limits_apply_per_forwarded_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis_client: Redis,
    redis_namespace: str,
    clean_database: None,
) -> None:
    async with (
        production_app(
            tmp_path,
            monkeypatch,
            redis_client,
            redis_namespace,
            rate_limit_login_ip=RateLimitSpec(limit=3, window_s=900),
        ) as running,
        running.client() as client,
    ):
        for n in range(3):  # three different unknown accounts from one client address
            assert (await login(client, f"guess{n}@example.com")).status_code == 401
        assert (await login(client, "guess3@example.com")).status_code == 429
        assert (
            await login(client, "guess3@example.com", forwarded_for=OTHER_CLIENT_IP)
        ).status_code == 401


# ── Origins and documentation ─────────────────────────────────


async def test_the_development_origin_is_refused(production: ProductionApp) -> None:
    async with production.client() as client:
        response = await client.post(
            "/api/v1/auth/register",
            json={"email": EMAIL},
            headers={"Origin": ALLOWED_ORIGIN, "X-Forwarded-For": CLIENT_IP},
        )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "csrf_failed"
    assert sql("SELECT count(*) FROM pending_registrations") == [(0,)]


async def test_api_documentation_is_disabled(production: ProductionApp) -> None:
    async with production.client() as client:
        for path in ("/api/docs", "/api/v1/openapi.json"):
            assert (await client.get(path)).status_code == 404, path
