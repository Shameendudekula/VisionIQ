"""Single-use WebSocket tickets (``POST /api/v1/live/ws-ticket``): the handshake the cloud
deployment uses when the browser cannot send the session cookie to the API's own address.

Pins: a ticket admits exactly once, only within its lifetime, only from the origin and for the
session that requested it, only while that session is valid; it is stored only as a hash; it is
never accepted alongside a malformed ticket entry; the cookie handshake is unchanged.
"""

# ruff: noqa: F811 - pytest fixtures imported from test_live are used as test parameters

import hashlib
import uuid
from typing import Any

import pytest
from redis.asyncio import Redis

from tests.auth_support import csrf_headers, sql
from tests.conftest import ALLOWED_ORIGIN
from tests.live_support import RunningWorker, jpeg_frame
from tests.test_live import (  # noqa: F401 - fixtures
    LiveApp,
    _start,
    live_app,
    live_overrides,
    live_worker_thread,
)
from visioniq.modules.live import protocol, tickets
from visioniq.modules.live import session as live_session
from visioniq.modules.live.session import CloseCode

URL = "/api/v1/live/ws-ticket"


async def _ticket(live: LiveApp) -> str:
    response = await live.client.post(URL, headers=csrf_headers(live.client))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["subprotocol"] == tickets.SUBPROTOCOL
    assert body["expires_in"] == live.settings.live_ws_ticket_ttl_s
    assert "no-store" in response.headers["cache-control"]
    ticket: str = body["ticket"]
    return ticket


def _ticket_headers(ticket: str, **extra: str) -> dict[str, str]:
    return {
        "origin": ALLOWED_ORIGIN,
        "sec-websocket-protocol": f"{tickets.SUBPROTOCOL}, {tickets.TICKET_PREFIX}{ticket}",
        **extra,
    }


async def _refused(live: LiveApp, headers: dict[str, str]) -> None:
    ws = live.socket(headers)
    assert (await ws.connect())["type"] == "websocket.accept"
    error = await ws.json()
    assert (error["type"], error["code"]) == ("error", "unauthenticated")
    assert await ws.closed() == CloseCode.UNAUTHENTICATED


async def test_a_ticket_admits_a_socket_without_cookies(
    live_app: LiveApp, live_worker_thread: RunningWorker
) -> None:
    await live_app.sign_in()
    ticket = await _ticket(live_app)
    ws = live_app.socket(_ticket_headers(ticket))  # no cookie header at all
    accepted = await ws.connect()
    assert accepted["type"] == "websocket.accept"
    # The server selects the protocol name, never echoes the ticket.
    assert accepted["subprotocol"] == tickets.SUBPROTOCOL
    await ws.send_json(_start(live_app))
    await ws.until("ready")
    await ws.send_bytes(protocol.client_frame(1, jpeg_frame()))
    assert (await ws.until("result"))["seq"] == 1
    await ws.finish()


async def test_a_ticket_works_once(live_app: LiveApp, live_worker_thread: RunningWorker) -> None:
    await live_app.sign_in()
    ticket = await _ticket(live_app)
    first = live_app.socket(_ticket_headers(ticket))
    await first.connect()
    await first.send_json(_start(live_app))
    await first.until("ready")
    await _refused(live_app, _ticket_headers(ticket))  # replay
    await first.finish()


async def test_tickets_are_stored_only_as_a_hash_and_expire(
    live_app: LiveApp, redis_client: Redis
) -> None:
    await live_app.sign_in()
    ticket = await _ticket(live_app)
    key = tickets.KEY_PREFIX + hashlib.sha256(ticket.encode()).hexdigest()
    raw = await redis_client.get(key)
    assert raw is not None and ticket.encode() not in raw
    ttl = await redis_client.ttl(key)
    assert 0 < ttl <= live_app.settings.live_ws_ticket_ttl_s
    keys = [k async for k in redis_client.scan_iter(match=tickets.KEY_PREFIX + "*")]
    assert all(ticket.encode() not in k for k in keys)
    await redis_client.pexpire(key, 1)  # as if its lifetime had passed
    await redis_client.delete(key)
    await _refused(live_app, _ticket_headers(ticket))


async def test_a_ticket_is_bound_to_its_origin(live_app: LiveApp, redis_client: Redis) -> None:
    await live_app.sign_in()
    (user_id,) = sql("SELECT id FROM users")[0]
    (token_hash,) = sql("SELECT token_hash FROM sessions WHERE revoked_at IS NULL")[0]
    foreign = await tickets.issue(
        redis_client,
        token_hash=bytes(token_hash),
        user_id=user_id,
        origin="https://other.example",
        ttl_s=30,
    )
    await _refused(live_app, _ticket_headers(foreign))
    # Redeeming consumed it even though it failed.
    key = tickets.KEY_PREFIX + hashlib.sha256(foreign.encode()).hexdigest()
    assert not await redis_client.exists(key)


async def test_a_ticket_from_a_revoked_session_is_worthless(live_app: LiveApp) -> None:
    await live_app.sign_in()
    ticket = await _ticket(live_app)
    sql("UPDATE sessions SET revoked_at = now()")
    await _refused(live_app, _ticket_headers(ticket))


async def test_a_ticket_for_another_user_is_refused(live_app: LiveApp, redis_client: Redis) -> None:
    await live_app.sign_in()
    (token_hash,) = sql("SELECT token_hash FROM sessions WHERE revoked_at IS NULL")[0]
    mismatched = await tickets.issue(
        redis_client,
        token_hash=bytes(token_hash),
        user_id=uuid.uuid4(),
        origin=ALLOWED_ORIGIN,
        ttl_s=30,
    )
    await _refused(live_app, _ticket_headers(mismatched))


async def test_a_ticket_socket_ends_when_its_session_is_revoked(
    live_app: LiveApp, live_worker_thread: RunningWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live_session, "REAUTH_INTERVAL_S", 0.0)
    await live_app.sign_in()
    ws = live_app.socket(_ticket_headers(await _ticket(live_app)))
    await ws.connect()
    await ws.send_json(_start(live_app))
    await ws.until("ready")
    await ws.send_bytes(protocol.client_frame(1, jpeg_frame()))
    await ws.until("result")
    sql("UPDATE sessions SET revoked_at = now()")
    await ws.send_bytes(protocol.client_frame(2, jpeg_frame()))
    assert (await ws.until("error"))["code"] == "session_revoked"
    assert await ws.closed() == CloseCode.UNAUTHENTICATED


@pytest.mark.parametrize(
    "entry",
    ["ticket.short", "ticket." + "a" * 42 + "!", "ticket." + "a" * 43 + ", ticket." + "b" * 43],
)
async def test_a_malformed_ticket_is_refused_even_with_a_valid_cookie(
    live_app: LiveApp, entry: str
) -> None:
    headers = await live_app.sign_in()
    await _refused(
        live_app, {**headers, "sec-websocket-protocol": f"{tickets.SUBPROTOCOL}, {entry}"}
    )


async def test_the_ticket_endpoint_needs_a_session_and_a_csrf_token(live_app: LiveApp) -> None:
    anonymous = await live_app.client.post(URL, headers={"origin": ALLOWED_ORIGIN})
    assert anonymous.status_code == 401
    await live_app.sign_in()
    without_token = await live_app.client.post(URL, headers={"origin": ALLOWED_ORIGIN})
    assert without_token.status_code == 403
    foreign: dict[str, Any] = {**csrf_headers(live_app.client), "origin": "https://evil.example"}
    assert (await live_app.client.post(URL, headers=foreign)).status_code == 403


async def test_the_cookie_handshake_is_unchanged(
    live_app: LiveApp, live_worker_thread: RunningWorker
) -> None:
    ws = live_app.socket(await live_app.sign_in())
    accepted = await ws.connect()
    assert accepted["type"] == "websocket.accept"
    assert accepted.get("subprotocol") is None
    await ws.send_json(_start(live_app))
    await ws.until("ready")
    await ws.finish()


# ── an on-demand runtime that is scaled to zero ───────────────

WAKE_KEY = "viq-test:live-wake"


@pytest.mark.parametrize(
    "live_overrides", [{"ml_on_demand": True, "ml_wake_key": WAKE_KEY, "ml_idle_s": 60}]
)
async def test_a_session_waits_for_an_on_demand_runtime_to_start(
    live_app: LiveApp, monkeypatch: pytest.MonkeyPatch, redis_client: Redis
) -> None:
    from tests.live_support import running_live_worker

    monkeypatch.setattr(live_session, "RUNTIME_POLL_S", 0.2)
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_start(live_app))
    starting = await ws.json()
    assert starting == {
        "type": "loading",
        "model_key": _start(live_app)["model_key"],
        "stage": "starting",
    }
    assert await redis_client.llen(WAKE_KEY) == 1  # the runtime was asked to start
    with running_live_worker(live_app.settings):  # ... and comes up
        await ws.until("ready")
        await ws.send_bytes(protocol.client_frame(1, jpeg_frame()))
        assert (await ws.until("result"))["seq"] == 1
        await ws.finish()
    await redis_client.delete(WAKE_KEY, WAKE_KEY + ":recent")


@pytest.mark.parametrize(
    "live_overrides", [{"ml_on_demand": True, "ml_wake_key": WAKE_KEY, "ml_idle_s": 60}]
)
async def test_a_runtime_that_never_starts_ends_the_session_as_offline(
    live_app: LiveApp, monkeypatch: pytest.MonkeyPatch, redis_client: Redis
) -> None:
    monkeypatch.setattr(live_session, "RUNTIME_POLL_S", 0.1)
    monkeypatch.setattr(live_session, "RUNTIME_START_WAIT_S", 0.5)
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_start(live_app))
    assert (await ws.until("error"))["code"] == "model_offline"
    assert await ws.closed() == CloseCode.UNAVAILABLE
    await redis_client.delete(WAKE_KEY, WAKE_KEY + ":recent")
