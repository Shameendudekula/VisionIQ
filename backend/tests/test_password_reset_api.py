"""The reset request reveals nothing about the address.
A reset-bound outbox event is dispatched as an email with a single-use link, and
confirming it replaces the password and signs out every session."""

import re

import pytest
from sqlalchemy.orm import Session, sessionmaker

from tests.auth_support import PASSWORD, AuthApp, csrf_headers, login, sign_up, sql
from tests.conftest import SAME_ORIGIN
from tests.dispatch_support import ScriptedSender, make_dispatcher

pytestmark = pytest.mark.integration

REQUEST = "/api/v1/auth/forgot"
CONFIRM = "/api/v1/auth/reset"
NEW_PASSWORD = "a brand new and much longer passphrase 42"
_LINK = re.compile(r"/reset#token=([A-Za-z0-9_-]{43})")


def _reset_events() -> list[tuple[object, ...]]:
    return [
        tuple(row)
        for row in sql(
            "SELECT e.status,r.reset_user_id,e.registration_id FROM email_outbox e "
            "JOIN pending_registrations r ON r.id=e.registration_id "
            "WHERE r.reset_user_id IS NOT NULL"
        )
    ]


def _send_one(sessions: sessionmaker[Session]) -> str:
    sender = ScriptedSender()
    assert make_dispatcher(sessions, sender).dispatch_once() == 1
    (email, _deadline) = sender.calls[0]
    assert email.rcpt_to == "alice@example.com"
    assert "Subject:" in email.message
    match = _LINK.search(email.message)
    assert match, "no reset link in the email"
    return match.group(1)


async def test_the_request_answers_alike_for_every_address(auth_app: AuthApp) -> None:
    client = auth_app.client
    await sign_up(client, "alice@example.com")
    known = await client.post(REQUEST, json={"email": "alice@example.com"}, headers=SAME_ORIGIN)
    unknown = await client.post(REQUEST, json={"email": "nobody@example.com"}, headers=SAME_ORIGIN)
    assert known.status_code == unknown.status_code == 202
    assert known.json() == unknown.json()
    events = _reset_events()
    assert len(events) == 1  # only the real account gets an email
    status, user_id, registration_id = events[0]
    assert status == "pending" and registration_id is not None
    (expected,) = sql("SELECT id FROM users WHERE email = 'alice@example.com'")[0]
    assert user_id == expected
    # The event holds no address, token or link.
    columns = {
        r[0]
        for r in sql(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'email_outbox'"
        )
    }
    assert not {"email", "token", "link"} & columns


async def test_a_reset_replaces_the_password_and_signs_everyone_out(
    auth_app: AuthApp, sessions: sessionmaker[Session]
) -> None:
    client = auth_app.client
    await sign_up(client, "alice@example.com")
    assert (await login(client, "alice@example.com")).status_code == 200
    assert (await client.get("/api/v1/auth/me")).status_code == 200
    old_cookies = dict(client.cookies.items())

    # Signed in, the request needs the session's CSRF token like any other.
    refused = await client.post(REQUEST, json={"email": "alice@example.com"}, headers=SAME_ORIGIN)
    assert refused.status_code == 403
    requested = await client.post(
        REQUEST, json={"email": "alice@example.com"}, headers=csrf_headers(client)
    )
    assert requested.status_code == 202
    token = _send_one(sessions)
    assert sql("SELECT count(*) FROM email_verification_tokens")[0][0] == 1
    assert _reset_events()[0][0] == "sent"

    client.cookies.clear()
    confirmed = await client.post(
        CONFIRM, json={"token": token, "password": NEW_PASSWORD}, headers=SAME_ORIGIN
    )
    assert confirmed.status_code == 200, confirmed.text

    # Every earlier session is gone.
    client.cookies.update(old_cookies)
    assert (await client.get("/api/v1/auth/me")).status_code == 401
    client.cookies.clear()
    assert (await login(client, "alice@example.com", PASSWORD)).status_code == 401
    assert (await login(client, "alice@example.com", NEW_PASSWORD)).status_code == 200

    # The link works once.
    client.cookies.clear()
    again = await client.post(
        CONFIRM, json={"token": token, "password": NEW_PASSWORD + "!"}, headers=SAME_ORIGIN
    )
    assert again.status_code == 400
    assert again.json()["error"]["code"] == "verification_token_invalid"

    events = [r[0] for r in sql("SELECT event FROM audit_events ORDER BY created_at, id")]
    assert "password_reset_completed" in events


async def test_expired_unknown_and_malformed_tokens_are_refused(
    auth_app: AuthApp, sessions: sessionmaker[Session]
) -> None:
    client = auth_app.client
    await sign_up(client, "alice@example.com")
    await client.post(REQUEST, json={"email": "alice@example.com"}, headers=SAME_ORIGIN)
    token = _send_one(sessions)
    sql(
        "UPDATE email_verification_tokens SET created_at = now() - interval '31 minutes', "
        "expires_at = now() - interval '1 minute'"
    )
    client.cookies.clear()
    for candidate in (token, "A" * 43, "short"):
        response = await client.post(
            CONFIRM, json={"token": candidate, "password": NEW_PASSWORD}, headers=SAME_ORIGIN
        )
        assert response.status_code == 400, response.text
        assert response.json()["error"]["code"] == (
            "verification_token_expired" if candidate == token else "verification_token_invalid"
        )
    assert (await login(client, "alice@example.com", PASSWORD)).status_code == 200


async def test_the_new_password_must_meet_the_policy(
    auth_app: AuthApp, sessions: sessionmaker[Session]
) -> None:
    client = auth_app.client
    await sign_up(client, "alice@example.com")
    await client.post(REQUEST, json={"email": "alice@example.com"}, headers=SAME_ORIGIN)
    token = _send_one(sessions)
    client.cookies.clear()
    weak = await client.post(
        CONFIRM, json={"token": token, "password": "short"}, headers=SAME_ORIGIN
    )
    assert weak.status_code == 422
    # The token was not used up by the refused attempt.
    ok = await client.post(
        CONFIRM, json={"token": token, "password": NEW_PASSWORD}, headers=SAME_ORIGIN
    )
    assert ok.status_code == 200


async def test_reset_requests_need_an_allowed_origin(auth_app: AuthApp) -> None:
    response = await auth_app.client.post(REQUEST, json={"email": "alice@example.com"})
    assert response.status_code == 403
    assert _reset_events() == []
