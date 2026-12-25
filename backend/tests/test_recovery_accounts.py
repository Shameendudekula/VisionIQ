"""Regression coverage for the recovery reset, account and outbox contracts."""

import re
from uuid import uuid4

import pytest

from tests import test_analysis_api
from tests.auth_support import PASSWORD, csrf_headers, login, sign_up, sql
from tests.conftest import SAME_ORIGIN
from tests.dispatch_support import ScriptedSender, make_dispatcher

pytestmark = pytest.mark.integration
analysis_app = test_analysis_api.analysis_app
analysis_app_factory = test_analysis_api.analysis_app_factory
AUTH = "/api/v1/auth/"
EMAIL = "alice@example.com"


async def queue_reset(client):
    return await client.post(AUTH + "forgot", json={"email": EMAIL}, headers=csrf_headers(client))


async def reset(client, token, password):
    return await client.post(
        AUTH + "reset", json={"token": token, "password": password}, headers=SAME_ORIGIN
    )


def deliver(sessions):
    sender = ScriptedSender()
    assert make_dispatcher(sessions, sender).dispatch_once() == 1
    [(email, _)] = sender.calls
    assert email.rcpt_to == EMAIL
    assert "Subject:" in email.message
    assert sql("SELECT status FROM email_outbox WHERE registration_id IS NOT NULL") == [("sent",)]
    token = re.search(r"/reset#token=([A-Za-z0-9_-]{43})", email.message)
    assert token and "/verify-email#" not in email.message
    assert sql("SELECT count(*) FROM email_verification_tokens") == [(1,)]
    return token[1]


async def test_reset_origin_admission_and_private_outbox(auth_app):
    client = auth_app.client
    await sign_up(client, EMAIL)
    refused = await client.post(AUTH + "forgot", json={"email": EMAIL})
    assert refused.status_code == 403
    assert not sql("SELECT id FROM pending_registrations")
    unknown = await client.post(
        AUTH + "forgot", json={"email": "unknown@example.org"}, headers=SAME_ORIGIN
    )
    assert not sql("SELECT id FROM pending_registrations")
    known = await queue_reset(client)
    assert known.status_code == unknown.status_code == 202 and known.json() == unknown.json()
    assert (await queue_reset(client)).status_code == 202
    assert sql(
        "SELECT status,users.id=reset_user_id FROM email_outbox e "
        "JOIN pending_registrations r ON r.id=e.registration_id "
        "JOIN users ON users.email=r.email"
    ) == [("pending", True)]
    columns = sql(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema=current_schema() AND table_name='email_outbox'"
    )
    assert columns and not {x[0] for x in columns}.intersection(
        {"token", "link", "email", "password"}
    )


async def test_reset_is_one_use_and_revokes_prior_signins(auth_app, sessions):
    client = auth_app.client
    await sign_up(client, EMAIL)
    assert (await login(client, EMAIL)).status_code == 200
    old = dict(client.cookies.items())
    refused = await client.post(AUTH + "forgot", json={"email": EMAIL}, headers=SAME_ORIGIN)
    assert refused.status_code == 403
    assert (await queue_reset(client)).status_code == 202
    token = deliver(sessions)
    client.cookies.clear()
    fresh = str(uuid4())
    assert (await reset(client, token, "short")).status_code == 422
    assert (await reset(client, token, fresh)).status_code == 200
    assert not sql("SELECT id FROM email_verification_tokens")
    assert not sql("SELECT id FROM pending_registrations")
    assert not sql("SELECT id FROM sessions WHERE revoked_at IS NULL")
    assert sql("SELECT event FROM audit_events WHERE event=\x27password_reset_completed\x27") == [
        ("password_reset_completed",)
    ]
    assert (await reset(client, token, str(uuid4()))).status_code == 400
    client.cookies.update(old)
    assert (await client.get(AUTH + "me")).status_code == 401
    client.cookies.clear()
    assert (await login(client, EMAIL, PASSWORD)).status_code == 401
    assert (await login(client, EMAIL, fresh)).status_code == 200


async def test_reset_invalid_or_expired_never_changes_password(auth_app, sessions):
    client = auth_app.client
    await sign_up(client, EMAIL)
    await queue_reset(client)
    token = deliver(sessions)
    sql(
        "UPDATE email_verification_tokens SET created_at=now()-interval '31 minutes', "
        "expires_at=now()-interval '1 minute'"
    )
    for candidate in [token, "A" * 43, "short"]:
        r = await reset(client, candidate, str(uuid4()))
        assert r.status_code == 400
        assert r.json()["error"]["code"] == (
            "verification_token_expired" if candidate == token else "verification_token_invalid"
        )
    assert (await login(client, EMAIL)).status_code == 200


async def test_account_preferences_and_session_scope(analysis_app):
    alice, bob = analysis_app.alice.client, analysis_app.bob.client
    path = AUTH + "me"
    assert (await alice.get(path)).json()["user"]["theme"] == "dark"
    for patch in [dict(theme="other"), dict(theme="light", email="spoof@example.org")]:
        r = await alice.patch(
            path, json=dict(display_name="Avery", **patch), headers=csrf_headers(alice)
        )
        assert r.status_code == 422
    patch = dict(display_name="Avery", theme="light")
    assert (await alice.patch(path, json=patch, headers=csrf_headers(alice))).status_code == 200
    user = (await alice.get(path)).json()["user"]
    assert patch.items() <= user.items()
    assert (await bob.get(path)).json()["user"]["theme"] == "dark"
    [session] = (await alice.get(AUTH + "sessions")).json()
    assert session["current"] and session["last_seen"] < session["expires"]
    assert not {"token", "token_hash", "password_hash"}.intersection(session)
    revoke = AUTH + "sessions/" + session["id"]
    await bob.delete(revoke, headers=csrf_headers(bob))
    assert (await alice.get(path)).status_code == 200
    assert (await alice.delete(revoke, headers=csrf_headers(alice))).status_code == 204
    assert (await alice.get(path)).status_code == 401
    assert (await bob.get(path)).status_code == 200


async def test_account_deletion_requires_proof_and_only_removes_owned_rows(analysis_app):
    alice, bob = analysis_app.alice.client, analysis_app.bob.client
    path = AUTH + "me"

    async def remove(password):
        return await alice.request(
            "DELETE", path, json={"password": password}, headers=csrf_headers(alice)
        )

    assert (await remove(str(uuid4()))).status_code == 403
    assert (await alice.get(path)).status_code == 200
    assert (await queue_reset(alice)).status_code == 202
    assert (await remove(PASSWORD)).status_code == 204
    assert (await alice.get(path)).status_code == 401
    assert (await bob.get(path)).status_code == 200
    assert sql("SELECT count(*) FROM users") == [(1,)]
    assert not sql("SELECT id FROM pending_registrations")
    assert sql("SELECT id::text FROM media_assets") == [(analysis_app.bob.media_id,)]
    assert sql("SELECT id::text FROM workspaces") == [(analysis_app.bob.workspace_id,)]
