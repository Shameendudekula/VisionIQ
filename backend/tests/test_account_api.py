"""``/api/v1/account`` (Settings), ``/api/v1/dashboard`` and ``/api/v1/notifications`` over HTTP:
every figure is counted from the workspace's own rows."""

import uuid
from pathlib import Path

import httpx
import pytest

from tests import analysis_api_support as support
from tests.analysis_api_support import AnalysisApp, submit
from tests.analysis_support import Script
from tests.auth_support import PASSWORD, csrf_headers, login, sql
from visioniq.modules.account.router import describe_agent

analysis_app = support.analysis_app
analysis_app_factory = support.analysis_app_factory
pytestmark = pytest.mark.integration

ACCOUNT = "/api/v1/account"


# ── preferences ───────────────────────────────────────────────


async def test_preferences_have_defaults_and_can_be_saved(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    defaults = (await client.get(f"{ACCOUNT}/preferences")).json()
    assert defaults == {
        "theme": "system",
        "notify_job_finished": True,
        "notify_job_failed": True,
        "default_confidence": 0.5,
    }
    chosen = {
        "theme": "dark",
        "notify_job_finished": False,
        "notify_job_failed": True,
        "default_confidence": 0.35,
    }
    saved = await client.put(f"{ACCOUNT}/preferences", json=chosen, headers=csrf_headers(client))
    assert saved.status_code == 200
    assert (await client.get(f"{ACCOUNT}/preferences")).json() == chosen
    # Bob's are untouched; bad values are refused.
    assert (await analysis_app.bob.client.get(f"{ACCOUNT}/preferences")).json() == defaults
    for bad in ({"theme": "neon"}, {"default_confidence": 0.99}, {"extra": True}):
        response = await client.put(
            f"{ACCOUNT}/preferences", json={**chosen, **bad}, headers=csrf_headers(client)
        )
        assert response.status_code == 422


# ── sessions ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("agent", "expected"),
    [
        (None, "Unknown browser"),
        (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 Version/17.0 "
            "Safari/605.1.15",
            "Safari on macOS",
        ),
        ("Mozilla/5.0 (Windows NT 10.0) Chrome/120.0 Safari/537.36 Edg/120.0", "Edge on Windows"),
        (
            "Mozilla/5.0 (X11; Linux x86_64; rv:120.0) Gecko/20100101 Firefox/120.0",
            "Firefox on Linux",
        ),
        ("curl/8.4.0", "curl"),
    ],
)
def test_browsers_are_described_coarsely(agent: str | None, expected: str) -> None:
    assert describe_agent(agent) == expected


async def test_sessions_can_be_listed_and_revoked(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    # Two more browsers sign in.
    other, third = (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=analysis_app.app), base_url="http://testserver"
        )
        for _ in range(2)
    )
    try:
        assert (await login(other, "alice@example.com")).status_code == 200
        assert (await login(third, "alice@example.com")).status_code == 200
        listed = (await client.get(f"{ACCOUNT}/sessions")).json()["items"]
        current = [s for s in listed if s["current"]]
        others = [s for s in listed if not s["current"]]
        assert len(current) == 1
        assert len(others) == 2
        assert {s["browser"] for s in listed} == {describe_agent(other.headers["user-agent"])}
        # The current session cannot be revoked here (sign out instead).
        own = await client.delete(
            f"{ACCOUNT}/sessions/{current[0]['id']}", headers=csrf_headers(client)
        )
        assert own.status_code == 404
        revoked = await client.delete(
            f"{ACCOUNT}/sessions/{others[0]['id']}", headers=csrf_headers(client)
        )
        assert revoked.status_code == 204
        rest = await client.post(f"{ACCOUNT}/sessions/revoke-others", headers=csrf_headers(client))
        assert rest.json() == {"revoked": 1}
        assert (await other.get("/api/v1/auth/me")).status_code == 401
        assert (await third.get("/api/v1/auth/me")).status_code == 401
        assert (await client.get("/api/v1/auth/me")).status_code == 200
        assert [
            s["current"] for s in (await client.get(f"{ACCOUNT}/sessions")).json()["items"]
        ] == [True]
        # Bob's sessions cannot be named by Alice.
        bob_sessions = (await analysis_app.bob.client.get(f"{ACCOUNT}/sessions")).json()["items"]
        foreign = await client.delete(
            f"{ACCOUNT}/sessions/{bob_sessions[0]['id']}", headers=csrf_headers(client)
        )
        assert foreign.status_code == 404
        assert (
            await client.delete(f"{ACCOUNT}/sessions/nope", headers=csrf_headers(client))
        ).status_code == 404
    finally:
        await other.aclose()
        await third.aclose()


async def test_the_security_log_lists_the_users_own_events(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    await client.post(f"{ACCOUNT}/sessions/revoke-others", headers=csrf_headers(client))
    events = (await client.get(f"{ACCOUNT}/audit")).json()["items"]
    names = [e["event"] for e in events]
    assert "login_succeeded" in names
    assert "sessions_revoked" in names
    assert names[0] == "sessions_revoked"  # newest first
    assert all("password" not in str(e["details"]).lower() for e in events)
    bob = [
        e["event"] for e in (await analysis_app.bob.client.get(f"{ACCOUNT}/audit")).json()["items"]
    ]
    assert "sessions_revoked" not in bob


# ── storage and deletion ──────────────────────────────────────


async def test_storage_usage_counts_the_workspace(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    created = (await submit(analysis_app.alice)).json()
    analysis_app.runner().run(uuid.UUID(created["id"]))
    usage = (await client.get(f"{ACCOUNT}/storage")).json()
    assert usage["images"] == 1
    assert usage["videos"] == 0
    (size,) = sql(
        "SELECT size_bytes FROM media_assets WHERE id = :m", m=analysis_app.alice.media_id
    )[0]
    assert usage["media_bytes"] == size
    assert usage["analyses"] == 1
    assert usage["profiles"] == 0
    assert usage["max_image_bytes"] == 20 * 1024 * 1024


async def test_deleting_the_account_removes_everything_it_owns(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    created = (await submit(analysis_app.alice)).json()
    analysis_app.runner().run(uuid.UUID(created["id"]))
    workspace = analysis_app.alice.workspace_id
    media_root = Path(analysis_app.app.state.settings.media_root)
    assert (media_root / "workspaces" / workspace).exists()

    wrong = await client.post(
        f"{ACCOUNT}/delete",
        json={"password": "not the password", "confirm": "DELETE"},
        headers=csrf_headers(client),
    )
    assert wrong.status_code == 403
    unconfirmed = await client.post(
        f"{ACCOUNT}/delete",
        json={"password": PASSWORD, "confirm": "yes"},
        headers=csrf_headers(client),
    )
    assert unconfirmed.status_code == 422

    deleted = await client.post(
        f"{ACCOUNT}/delete",
        json={"password": PASSWORD, "confirm": "DELETE"},
        headers=csrf_headers(client),
    )
    assert deleted.status_code == 204
    assert "viq_session" in deleted.headers.get("set-cookie", "")
    assert sql("SELECT count(*) FROM users WHERE email = 'alice@example.com'") == [(0,)]
    assert sql("SELECT count(*) FROM workspaces WHERE id = :w", w=workspace) == [(0,)]
    for table in ("media_assets", "analysis_jobs", "run_measurements"):
        assert sql(f"SELECT count(*) FROM {table} WHERE workspace_id = :w", w=workspace) == [(0,)]  # noqa: S608
    assert not (media_root / "workspaces" / workspace).exists()
    # The audit event keeps no user reference.
    assert sql("SELECT user_id FROM audit_events WHERE event = 'account_deleted'") == [(None,)]
    # Bob is unaffected; Alice can no longer sign in.
    assert (
        await analysis_app.bob.client.get(f"/api/v1/media/{analysis_app.bob.media_id}")
    ).status_code == 200
    client.cookies.clear()
    assert (await login(client, "alice@example.com")).status_code == 401


# ── dashboard and notifications ───────────────────────────────


async def test_the_dashboard_counts_the_workspace(analysis_app: AnalysisApp) -> None:
    client = analysis_app.alice.client
    empty = (await client.get("/api/v1/dashboard")).json()
    assert empty["analyses"]["total"] == 0
    assert empty["analyses"]["success_rate"] is None
    assert empty["latency"]["runs_7d"] == 0

    ok = (await submit(analysis_app.alice, params={"confidence": 0.2})).json()
    analysis_app.runner().run(uuid.UUID(ok["id"]))
    bad = (await submit(analysis_app.alice)).json()
    analysis_app.runner(Script(error=RuntimeError("x"))).run(uuid.UUID(bad["id"]))

    board = (await client.get("/api/v1/dashboard")).json()
    assert board["media"]["images"] == 1
    assert board["media"]["videos"] == 0
    analyses = board["analyses"]
    assert (analyses["total"], analyses["succeeded"], analyses["failed"]) == (2, 1, 1)
    assert analyses["success_rate"] == pytest.approx(0.5)
    assert analyses["by_task"] == {"detection": 2}
    (today,) = sql("SELECT CAST(date_trunc('day', now()) AS date)")[0]  # the server's day
    assert board["activity"] == [
        {"day": today.isoformat(), "analyses": 2, "succeeded": 1, "failed": 1}
    ]
    assert board["latency"]["runs_7d"] >= 1
    assert [r["id"] for r in board["recent"]] == [bad["id"], ok["id"]]
    assert {c["label"]: c["count"] for c in board["top_classes"]} == {
        "person": 1,
        "car": 1,
        "dog": 1,
    }
    # Bob's dashboard is empty.
    assert (await analysis_app.bob.client.get("/api/v1/dashboard")).json()["analyses"]["total"] == 0


async def test_notifications_follow_preferences_and_can_be_marked_read(
    analysis_app: AnalysisApp,
) -> None:
    client = analysis_app.alice.client
    ok = (await submit(analysis_app.alice)).json()
    analysis_app.runner().run(uuid.UUID(ok["id"]))
    bad = (await submit(analysis_app.alice)).json()
    analysis_app.runner(Script(error=RuntimeError("x"))).run(uuid.UUID(bad["id"]))

    listed = (await client.get("/api/v1/notifications")).json()
    assert listed["unread"] == 2
    assert {(i["id"], i["status"]) for i in listed["items"]} == {
        (ok["id"], "succeeded"),
        (bad["id"], "failed"),
    }
    assert all(i["unread"] for i in listed["items"])

    await client.put(
        f"{ACCOUNT}/preferences",
        json={
            "theme": "system",
            "notify_job_finished": True,
            "notify_job_failed": False,
            "default_confidence": 0.5,
        },
        headers=csrf_headers(client),
    )
    only_ok = (await client.get("/api/v1/notifications")).json()
    assert [i["id"] for i in only_ok["items"]] == [ok["id"]]

    seen = await client.post("/api/v1/notifications/seen", headers=csrf_headers(client))
    assert seen.status_code == 204
    after = (await client.get("/api/v1/notifications")).json()
    assert after["unread"] == 0
    assert after["seen_at"] is not None
    assert not any(i["unread"] for i in after["items"])
    assert (await analysis_app.bob.client.get("/api/v1/notifications")).json()["items"] == []
