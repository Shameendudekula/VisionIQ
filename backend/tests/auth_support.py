"""Support for auth API integration tests: the real app against ``visioniq_test`` and Redis DB 15.

- Argon2 uses cheap parameters (the approved parameters are pinned by test_passwords.py).
- Rate-limit keys live under the test's own Redis namespace, removed by ``redis_client``.
- Identity, outbox, media and analysis tables are emptied before and after each test (test
  database only).
- :func:`issue_token` stands in for the dispatcher's token transaction (same columns, hash only),
  so verification can be exercised without sending email.
"""

import functools
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool

from tests.admission_support import CHEAP, CountingHasher
from tests.conftest import (
    SAME_ORIGIN,
    TEST_DATABASE_URL,
    assert_is_test_database,
)
from visioniq.core.config import Settings
from visioniq.core.security import rate_limit
from visioniq.core.security.opaque_tokens import generate_token
from visioniq.modules.identity import resources

PASSWORD = "violet orbit lantern 42"
DISPLAY_NAME = "Ada Lovelace"
TABLES = (
    "detections, analysis_jobs, media_assets, email_verification_tokens, email_outbox, "
    "pending_registrations, workspaces, sessions, users"
)


def empty_tables() -> None:
    assert_is_test_database(TEST_DATABASE_URL)
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            connection.execute(text(f"TRUNCATE {TABLES}"))
    finally:
        engine.dispose()


def sql(statement: str, **params: Any) -> list[Any]:
    """Run one statement on the test database in its own committed transaction."""
    assert_is_test_database(TEST_DATABASE_URL)
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            result = connection.execute(text(statement), params)
            return list(result.all()) if result.returns_rows else []
    finally:
        engine.dispose()


@dataclass
class AuthApp:
    app: FastAPI
    client: httpx.AsyncClient
    hashers: list[CountingHasher]

    @property
    def hasher(self) -> CountingHasher:
        return self.hashers[-1]


def patch_auth_resources(monkeypatch: pytest.MonkeyPatch, namespace: str) -> list[CountingHasher]:
    hashers: list[CountingHasher] = []

    def cheap_hasher(settings: Settings) -> CountingHasher:
        hasher = CountingHasher(concurrency=4, queue_timeout_s=2.0, parameters=CHEAP)
        hashers.append(hasher)
        return hasher

    monkeypatch.setattr(resources, "create_password_hasher", cheap_hasher)
    monkeypatch.setattr(
        resources,
        "RateLimitKeys",
        functools.partial(rate_limit.RateLimitKeys, prefix=f"{namespace}:rl:v1"),
    )
    return hashers


# ── Flows ─────────────────────────────────────────────────────


async def register(client: httpx.AsyncClient, email: str) -> httpx.Response:
    return await client.post("/api/v1/auth/register", json={"email": email}, headers=SAME_ORIGIN)


def issue_token(email: str, *, expired: bool = False) -> str:
    """Insert a token for the registration's newest event, as the dispatcher would."""
    token = generate_token()
    rows = sql(
        "SELECT r.id, e.id FROM pending_registrations r JOIN email_outbox e "
        "ON e.registration_id = r.id WHERE r.email = :email ORDER BY e.created_at DESC LIMIT 1",
        email=email,
    )
    assert rows, f"no registration with an event for {email}"
    registration_id, event_id = rows[0]
    created, expires = (
        ("now() - interval '25 hours'", "now() - interval '1 hour'")
        if expired
        else ("now()", "now() + interval '24 hours'")
    )
    sql(
        "INSERT INTO email_verification_tokens "  # noqa: S608 - fixed SQL fragments only
        "(id, registration_id, outbox_event_id, email, token_hash, created_at, expires_at) "
        f"VALUES (gen_random_uuid(), :r, :e, :email, :h, {created}, {expires})",
        r=registration_id,
        e=event_id,
        email=email,
        h=token.token_hash,
    )
    return token.value


async def verify(
    client: httpx.AsyncClient,
    token: str,
    *,
    password: str = PASSWORD,
    display_name: str = DISPLAY_NAME,
) -> httpx.Response:
    return await client.post(
        "/api/v1/auth/verify-email",
        json={"token": token, "password": password, "display_name": display_name},
        headers=SAME_ORIGIN,
    )


async def sign_up(client: httpx.AsyncClient, email: str, password: str = PASSWORD) -> None:
    assert (await register(client, email)).status_code == 202
    assert (await verify(client, issue_token(email), password=password)).status_code == 201


async def login(client: httpx.AsyncClient, email: str, password: str = PASSWORD) -> httpx.Response:
    return await client.post(
        "/api/v1/auth/login", json={"email": email, "password": password}, headers=SAME_ORIGIN
    )


def csrf_headers(client: httpx.AsyncClient) -> dict[str, str]:
    return {**SAME_ORIGIN, "X-CSRF-Token": client.cookies.get("viq_csrf") or ""}
