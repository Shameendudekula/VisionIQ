"""Login, sessions, /me, logout and password change through the real API."""

import asyncio
import hashlib
import threading

import httpx
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool

from tests.auth_support import (
    PASSWORD,
    AuthApp,
    csrf_headers,
    login,
    sign_up,
    sql,
)
from tests.conftest import SAME_ORIGIN, TEST_DATABASE_URL
from visioniq.core.security.opaque_tokens import parse_token

pytestmark = pytest.mark.integration

EMAIL = "grace@example.com"
NEW_PASSWORD = "a completely new passphrase 99"


def set_cookies(response: httpx.Response) -> dict[str, str]:
    """Set-Cookie headers by cookie name."""
    return {header.split("=", 1)[0]: header for header in response.headers.get_list("set-cookie")}


def replace_cookie(client: httpx.AsyncClient, name: str, value: str) -> None:
    """Replace the jar's cookie (same domain), so exactly one cookie of that name is sent."""
    client.cookies.delete(name)
    client.cookies.set(name, value, domain="testserver.local")
    assert client.cookies.get(name) == value


def session_rows() -> list[tuple[bytes, bool]]:
    return [
        (bytes(row[0]), row[1])
        for row in sql(
            "SELECT token_hash, revoked_at IS NOT NULL FROM sessions ORDER BY created_at"
        )
    ]


@pytest.fixture
async def account(auth_app: AuthApp) -> AuthApp:
    await sign_up(auth_app.client, EMAIL)
    auth_app.client.cookies.clear()
    auth_app.hasher.started = 0
    return auth_app


async def signed_in(account: AuthApp) -> httpx.AsyncClient:
    response = await login(account.client, EMAIL)
    assert response.status_code == 200
    return account.client


# ── Login ─────────────────────────────────────────────────────


async def test_login_issues_session_csrf_and_device_cookies(account: AuthApp) -> None:
    response = await login(account.client, EMAIL.upper())

    assert response.status_code == 200
    body = response.json()
    assert body["user"]["email"] == EMAIL
    assert body["workspace"]["name"] == "Personal"
    assert set(body["user"]) == {"id", "email", "display_name", "created_at", "theme"}
    assert body["user"]["theme"] == "dark"
    assert response.headers["cache-control"] == "no-store"
    cookies = set_cookies(response)
    assert set(cookies) == {"viq_session", "viq_csrf", "viq_device"}
    assert "HttpOnly" in cookies["viq_session"]
    assert "SameSite=lax" in cookies["viq_session"]
    assert "Path=/" in cookies["viq_session"]
    assert "HttpOnly" not in cookies["viq_csrf"]
    assert "HttpOnly" in cookies["viq_device"]
    assert "SameSite=strict" in cookies["viq_device"]
    assert "Domain" not in cookies["viq_session"]
    # Only the SHA-256 of the cookie value is stored.
    raw = parse_token(account.client.cookies["viq_session"])
    assert raw is not None
    assert session_rows() == [(hashlib.sha256(raw).digest(), False)]
    assert sql("SELECT last_login_at IS NOT NULL FROM users") == [(True,)]


@pytest.mark.parametrize("case", ["wrong_password", "unknown", "inactive", "unverified"])
async def test_every_failure_is_the_same_generic_401(account: AuthApp, case: str) -> None:
    email, password = EMAIL, PASSWORD
    if case == "wrong_password":
        password = "not the right password at all"
    elif case == "unknown":
        email = "nobody@example.com"
    elif case == "inactive":
        sql("UPDATE users SET is_active = false")
    else:
        sql("UPDATE users SET email_verified_at = NULL")

    response = await login(account.client, email, password)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_credentials"
    assert response.json()["error"]["message"] == "The email address or password is incorrect."
    assert "set-cookie" not in response.headers
    assert session_rows() == []
    assert account.hasher.started == 1  # one Argon2 verification in every case


async def test_login_revokes_only_the_incoming_session(account: AuthApp) -> None:
    other_device = httpx.AsyncClient(
        transport=account.client._transport, base_url="http://testserver"
    )
    async with other_device:
        assert (await login(other_device, EMAIL)).status_code == 200
    client = await signed_in(account)
    assert (await login(client, EMAIL)).status_code == 200
    # other device: active; first session of this browser: revoked; newest: active
    assert [revoked for _, revoked in session_rows()] == [False, True, False]


async def test_login_is_rate_limited_per_account(account: AuthApp) -> None:
    for _ in range(15):
        assert (await login(account.client, EMAIL, "wrong password guess")).status_code == 401
    blocked = await login(account.client, EMAIL)
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) > 0


async def test_login_requires_an_allowed_origin(account: AuthApp) -> None:
    response = await account.client.post(
        "/api/v1/auth/login", json={"email": EMAIL, "password": PASSWORD}
    )
    assert response.status_code == 403
    assert session_rows() == []


# ── Current user ──────────────────────────────────────────────


async def test_me_returns_the_signed_in_user(account: AuthApp) -> None:
    client = await signed_in(account)
    response = await client.get("/api/v1/auth/me")
    assert response.status_code == 200
    assert response.json()["user"]["email"] == EMAIL
    assert response.headers["cache-control"] == "no-store"
    assert "set-cookie" not in response.headers  # the CSRF cookie is valid: not re-issued


@pytest.mark.parametrize(
    "case",
    ["missing", "malformed", "unknown", "revoked", "expired", "idle", "inactive", "unverified"],
)
async def test_me_rejects_every_invalid_session(account: AuthApp, case: str) -> None:
    client = await signed_in(account)
    if case == "missing":
        client.cookies.delete("viq_session")
    elif case == "malformed":
        replace_cookie(client, "viq_session", "not-a-token")
    elif case == "unknown":
        replace_cookie(client, "viq_session", "A" * 43)
    elif case == "revoked":
        sql("UPDATE sessions SET revoked_at = now()")
    elif case == "expired":
        sql(
            "UPDATE sessions SET created_at = now() - interval '8 days', "
            "last_seen_at = now(), expires_at = now() - interval '1 day'"
        )
    elif case == "idle":
        sql("UPDATE sessions SET last_seen_at = now() - interval '25 hours'")
    elif case == "inactive":
        sql("UPDATE users SET is_active = false")
    else:  # security review F8: the address stopped being verified after sign-in
        sql("UPDATE users SET email_verified_at = NULL")

    response = await client.get("/api/v1/auth/me")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthenticated"
    assert "set-cookie" not in response.headers


async def test_me_reissues_a_missing_or_invalid_csrf_cookie(account: AuthApp) -> None:
    client = await signed_in(account)
    for broken in (None, "v1.forged.value"):
        if broken is None:
            client.cookies.delete("viq_csrf")
        else:
            replace_cookie(client, "viq_csrf", broken)
        response = await client.get("/api/v1/auth/me")
        assert response.status_code == 200
        assert set(set_cookies(response)) == {"viq_csrf"}
        # The re-issued token is accepted by the CSRF check.
        patch = await client.patch(
            "/api/v1/auth/me", json={"display_name": "Grace"}, headers=csrf_headers(client)
        )
        assert patch.status_code == 200


async def test_last_seen_is_written_at_most_every_five_minutes(account: AuthApp) -> None:
    client = await signed_in(account)
    sql("UPDATE sessions SET last_seen_at = now() - interval '2 minutes'")
    (before,) = sql("SELECT last_seen_at FROM sessions")[0]
    await client.get("/api/v1/auth/me")
    assert sql("SELECT last_seen_at FROM sessions") == [(before,)]
    sql("UPDATE sessions SET last_seen_at = now() - interval '6 minutes'")
    await client.get("/api/v1/auth/me")
    (after,) = sql("SELECT last_seen_at FROM sessions")[0]
    assert after > before


# ── Update the display name ───────────────────────────────────


async def test_patch_me_changes_only_the_display_name(account: AuthApp) -> None:
    client = await signed_in(account)
    response = await client.patch(
        "/api/v1/auth/me", json={"display_name": "  Grace Hopper "}, headers=csrf_headers(client)
    )
    assert response.status_code == 200
    assert response.json()["user"]["display_name"] == "Grace Hopper"
    assert sql("SELECT display_name, email FROM users") == [("Grace Hopper", EMAIL)]


@pytest.mark.parametrize(
    "payload",
    [
        {"display_name": "X", "email": "attacker@example.com"},
        {"email": "attacker@example.com"},
        {"display_name": "X", "is_active": False},
        {"display_name": "evil‮name"},
        {"display_name": ""},
    ],
)
async def test_patch_me_rejects_other_fields_and_invalid_names(
    account: AuthApp, payload: dict[str, object]
) -> None:
    client = await signed_in(account)
    response = await client.patch("/api/v1/auth/me", json=payload, headers=csrf_headers(client))
    assert response.status_code == 422
    assert sql("SELECT email, is_active FROM users") == [(EMAIL, True)]


async def test_patch_me_rejects_an_invisible_display_name(account: AuthApp) -> None:
    """Security review F9: the stored name stays as it was."""
    client = await signed_in(account)
    before = sql("SELECT display_name FROM users")
    response = await client.patch(
        "/api/v1/auth/me", json={"display_name": "\u2060\u200b\u3164"}, headers=csrf_headers(client)
    )
    assert response.status_code == 422
    details = response.json()["error"]["details"]
    assert [detail["type"] for detail in details] == ["display_name_not_visible"]
    assert sql("SELECT display_name FROM users") == before


async def test_patch_me_requires_the_csrf_token(account: AuthApp) -> None:
    client = await signed_in(account)
    response = await client.patch(
        "/api/v1/auth/me", json={"display_name": "Changed"}, headers=SAME_ORIGIN
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "csrf_failed"


async def test_a_user_can_change_only_their_own_account(account: AuthApp) -> None:
    await sign_up(account.client, "other@example.com")
    account.client.cookies.clear()
    client = await signed_in(account)
    await client.patch(
        "/api/v1/auth/me", json={"display_name": "Mine"}, headers=csrf_headers(client)
    )
    names = dict(sql("SELECT email, display_name FROM users"))
    assert names == {EMAIL: "Mine", "other@example.com": "Ada Lovelace"}


# ── Logout ────────────────────────────────────────────────────


async def test_logout_revokes_and_clears_with_the_original_attributes(account: AuthApp) -> None:
    client = await signed_in(account)
    response = await client.post("/api/v1/auth/logout", headers=csrf_headers(client))

    assert response.status_code == 204
    assert response.content == b""
    assert response.headers["cache-control"] == "no-store"
    cleared = set_cookies(response)
    assert set(cleared) == {"viq_session", "viq_csrf"}  # the device cookie is kept by design
    for header in cleared.values():
        assert "Max-Age=0" in header
        assert "Path=/" in header
        assert "SameSite=lax" in header
    assert "HttpOnly" in cleared["viq_session"]
    assert "HttpOnly" not in cleared["viq_csrf"]
    assert [revoked for _, revoked in session_rows()] == [True]
    assert (await client.get("/api/v1/auth/me")).status_code == 401


async def test_logout_is_safe_to_repeat_and_without_a_session(account: AuthApp) -> None:
    client = await signed_in(account)
    stale_cookies = dict(client.cookies)
    assert (
        await client.post("/api/v1/auth/logout", headers=csrf_headers(client))
    ).status_code == 204
    # The same (now revoked) session again: still 204, nothing changes.
    for name, value in stale_cookies.items():
        replace_cookie(client, name, value)
    assert (
        await client.post("/api/v1/auth/logout", headers=csrf_headers(client))
    ).status_code == 204
    client.cookies.clear()
    assert (await client.post("/api/v1/auth/logout", headers=SAME_ORIGIN)).status_code == 204


async def test_logout_with_a_session_requires_origin_and_csrf(account: AuthApp) -> None:
    client = await signed_in(account)
    missing_token = await client.post("/api/v1/auth/logout", headers=SAME_ORIGIN)
    missing_origin = await client.post(
        "/api/v1/auth/logout", headers={"X-CSRF-Token": client.cookies["viq_csrf"]}
    )
    assert (missing_token.status_code, missing_origin.status_code) == (403, 403)
    assert [revoked for _, revoked in session_rows()] == [False]


# ── Password change ───────────────────────────────────────────


async def change_password(
    client: httpx.AsyncClient, current: str = PASSWORD, new: str = NEW_PASSWORD
) -> httpx.Response:
    return await client.post(
        "/api/v1/auth/password",
        json={"current_password": current, "new_password": new},
        headers=csrf_headers(client),
    )


async def test_password_change_rotates_everything(account: AuthApp) -> None:
    other_device = httpx.AsyncClient(
        transport=account.client._transport, base_url="http://testserver"
    )
    async with other_device:
        assert (await login(other_device, EMAIL)).status_code == 200
        client = await signed_in(account)
        old_device = client.cookies["viq_device"]
        (old_hash,) = sql("SELECT password_hash FROM users")[0]

        response = await change_password(client)

        assert response.status_code == 204
        assert set(set_cookies(response)) == {"viq_session", "viq_csrf", "viq_device"}
        assert client.cookies["viq_device"] != old_device
        (new_hash,) = sql("SELECT password_hash FROM users")[0]
        assert new_hash != old_hash
        assert new_hash.startswith("$argon2id$")
        # Every earlier session is revoked (both devices); only the fresh one is active.
        assert [revoked for _, revoked in session_rows()] == [True, True, False]
        assert (await other_device.get("/api/v1/auth/me")).status_code == 401
        assert (await client.get("/api/v1/auth/me")).status_code == 200

    client.cookies.clear()
    assert (await login(client, EMAIL, PASSWORD)).status_code == 401
    assert (await login(client, EMAIL, NEW_PASSWORD)).status_code == 200


async def test_a_wrong_current_password_is_403_and_counted(account: AuthApp) -> None:
    client = await signed_in(account)
    for _ in range(5):
        response = await change_password(client, current="wrong current password")
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "invalid_credentials"
    assert (await change_password(client)).status_code == 429
    assert [revoked for _, revoked in session_rows()] == [False]  # nothing changed


async def test_reusing_the_current_password_is_rejected(account: AuthApp) -> None:
    client = await signed_in(account)
    response = await change_password(client, new=PASSWORD)
    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["type"] == "password_reused"


async def test_new_password_policy_applies(account: AuthApp) -> None:
    client = await signed_in(account)
    response = await change_password(client, new="short")
    assert response.status_code == 422
    assert "short" not in response.json()["error"]["message"]


async def test_password_change_requires_a_session_and_csrf(account: AuthApp) -> None:
    client = await signed_in(account)
    no_csrf = await client.post(
        "/api/v1/auth/password",
        json={"current_password": PASSWORD, "new_password": NEW_PASSWORD},
        headers=SAME_ORIGIN,
    )
    assert no_csrf.status_code == 403
    client.cookies.clear()
    anonymous = await client.post(
        "/api/v1/auth/password",
        json={"current_password": PASSWORD, "new_password": NEW_PASSWORD},
        headers=SAME_ORIGIN,
    )
    assert anonymous.status_code == 401


async def test_a_lost_password_change_race_returns_401_and_writes_nothing(
    account: AuthApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another change commits while this one is hashing: the stored hash no longer matches."""
    client = await signed_in(account)
    hasher = account.hasher
    original_hash = hasher.hash

    async def hash_then_lose_the_race(password: str, **kwargs: object) -> str:
        result = await original_hash(password, **kwargs)  # type: ignore[arg-type]
        sql("UPDATE users SET password_hash = '$argon2id$v=19$changed-by-someone-else'")
        return result

    monkeypatch.setattr(hasher, "hash", hash_then_lose_the_race)
    response = await change_password(client)

    assert response.status_code == 401
    assert sql("SELECT password_hash FROM users") == [("$argon2id$v=19$changed-by-someone-else",)]
    assert [revoked for _, revoked in session_rows()] == [False]  # no session revoked or added


async def test_concurrent_password_changes_let_exactly_one_win(
    account: AuthApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Security review F8: two real requests in flight at once (two tabs, one session). Both
    verify the current password and hash their new one before either commits (a barrier holds
    them), so both race for the user row with the same verified hash: exactly one wins."""
    client = await signed_in(account)
    hasher = account.hasher
    original_hash = hasher.hash
    both_hashed = asyncio.Barrier(2)

    async def hash_then_wait_for_the_other(password: str, **kwargs: object) -> str:
        result = await original_hash(password, **kwargs)  # type: ignore[arg-type]
        async with asyncio.timeout(10):
            await both_hashed.wait()
        return result

    monkeypatch.setattr(hasher, "hash", hash_then_wait_for_the_other)
    candidates = (NEW_PASSWORD, "another brand new passphrase 77")
    responses = await asyncio.gather(*(change_password(client, new=new) for new in candidates))

    assert sorted(response.status_code for response in responses) == [204, 401]
    [lost] = [response for response in responses if response.status_code == 401]
    assert lost.json()["error"]["code"] == "unauthenticated"
    assert "set-cookie" not in lost.headers
    winner, loser = (
        candidates if responses[0].status_code == 204 else (candidates[1], candidates[0])
    )
    # The original session and nothing else is revoked; one fresh session, the winner's.
    assert [revoked for _, revoked in session_rows()] == [True, False]
    assert (await client.get("/api/v1/auth/me")).status_code == 200
    monkeypatch.setattr(hasher, "hash", original_hash)
    client.cookies.clear()
    assert (await login(client, EMAIL, loser)).status_code == 401
    assert (await login(client, EMAIL, winner)).status_code == 200


# ── Argon2 never inside a transaction or row lock ─────────────


async def test_no_database_connection_is_held_during_any_argon2_operation(
    account: AuthApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = account.app.state.resources.engine.sync_engine.pool
    hasher = account.hasher
    held: list[int] = []
    argon2 = hasher._argon2

    class Spy:
        def __getattr__(self, name: str) -> object:
            return getattr(argon2, name)

        def hash(self, *args: object, **kwargs: object) -> str:
            held.append(pool.checkedout())
            return argon2.hash(*args, **kwargs)  # type: ignore[arg-type]

        def verify(self, *args: object, **kwargs: object) -> bool:
            held.append(pool.checkedout())
            return argon2.verify(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(hasher, "_argon2", Spy())
    client = await signed_in(account)  # verify
    assert (await change_password(client)).status_code == 204  # verify + hash
    await sign_up(client, "third@example.com")  # verification: hash
    assert len(held) == 4
    assert held == [0, 0, 0, 0]


async def test_the_user_row_is_not_locked_while_the_new_password_hashes(
    account: AuthApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await signed_in(account)
    hasher = account.hasher
    started, release = threading.Event(), threading.Event()
    argon2 = hasher._argon2

    class Blocking:
        def __getattr__(self, name: str) -> object:
            return getattr(argon2, name)

        def hash(self, *args: object, **kwargs: object) -> str:
            started.set()
            release.wait(5)
            return argon2.hash(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(hasher, "_argon2", Blocking())
    task = asyncio.create_task(change_password(client))
    await asyncio.to_thread(started.wait, 5)
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        with engine.begin() as connection:  # would raise LockNotAvailable if a lock were held
            connection.execute(text("SELECT 1 FROM users FOR UPDATE NOWAIT"))
    finally:
        engine.dispose()
        release.set()
    assert (await task).status_code == 204
