"""Workspace access (B4-A): the workspace a request acts in comes from its session; a workspace
identifier from the client resolves only to a workspace the user may access, otherwise 404.

Two real users sign up and sign in against the real app (visioniq_test, Redis DB 15). The routes
under ``/api/v1/_test`` are mounted by these tests only: no public endpoint takes a workspace
identifier yet, and the first workspace-owned resources (media, analyses) arrive in Phase 3.
"""

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx
import pytest
from sqlalchemy import Column, MetaData, Table, Uuid, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from tests.auth_support import AuthApp, csrf_headers, login, sign_up
from visioniq.modules.identity.dependencies import AccessibleWorkspaceDep, CurrentWorkspaceDep
from visioniq.modules.identity.workspaces import WorkspaceScope, parse_workspace_id

pytestmark = pytest.mark.integration

ALICE = "alice@example.com"
BOB = "bob@example.com"


@dataclass
class Member:
    client: httpx.AsyncClient
    user_id: str
    workspace_id: str


@dataclass
class TwoUsers:
    alice: Member
    bob: Member
    anonymous: httpx.AsyncClient


def _mount_probe_routes(auth_app: AuthApp) -> None:
    app = auth_app.app

    async def current(scope: CurrentWorkspaceDep) -> dict[str, str]:
        return {"workspace_id": str(scope.workspace_id), "user_id": str(scope.user_id)}

    async def accessible(scope: AccessibleWorkspaceDep) -> dict[str, str]:
        return {"workspace_id": str(scope.workspace_id), "user_id": str(scope.user_id)}

    app.add_api_route("/api/v1/_test/workspace", current)
    app.add_api_route("/api/v1/_test/workspaces/{workspace_id}", accessible)


async def _member(auth_app: AuthApp, email: str) -> Member:
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=auth_app.app), base_url="http://testserver"
    )
    response = await login(client, email)
    assert response.status_code == 200
    body = response.json()
    return Member(client=client, user_id=body["user"]["id"], workspace_id=body["workspace"]["id"])


@pytest.fixture
async def users(auth_app: AuthApp) -> AsyncIterator[TwoUsers]:
    await sign_up(auth_app.client, ALICE)
    await sign_up(auth_app.client, BOB)
    auth_app.client.cookies.clear()
    _mount_probe_routes(auth_app)
    alice, bob = await _member(auth_app, ALICE), await _member(auth_app, BOB)
    try:
        yield TwoUsers(alice=alice, bob=bob, anonymous=auth_app.client)
    finally:
        await alice.client.aclose()
        await bob.client.aclose()


def _without_request_id(response: httpx.Response) -> dict[str, object]:
    error = dict(response.json()["error"])
    error.pop("request_id", None)
    return error


async def test_the_current_workspace_comes_from_the_session(users: TwoUsers) -> None:
    for member in (users.alice, users.bob):
        response = await member.client.get("/api/v1/_test/workspace")
        assert response.status_code == 200
        assert response.json() == {"workspace_id": member.workspace_id, "user_id": member.user_id}
    assert users.alice.workspace_id != users.bob.workspace_id


async def test_a_client_cannot_choose_its_current_workspace(users: TwoUsers) -> None:
    """Whatever the request names, the session decides (query string, header, cookie)."""
    users.alice.client.cookies.set("workspace_id", users.bob.workspace_id)
    response = await users.alice.client.get(
        "/api/v1/_test/workspace",
        params={"workspace_id": users.bob.workspace_id},
        headers={"X-Workspace-ID": users.bob.workspace_id},
    )
    assert response.status_code == 200
    assert response.json()["workspace_id"] == users.alice.workspace_id


async def test_the_owner_can_open_their_workspace(users: TwoUsers) -> None:
    response = await users.alice.client.get(f"/api/v1/_test/workspaces/{users.alice.workspace_id}")
    assert response.status_code == 200
    assert response.json()["workspace_id"] == users.alice.workspace_id
    # Another spelling of the same identifier names the same workspace.
    upper = await users.alice.client.get(
        f"/api/v1/_test/workspaces/{users.alice.workspace_id.upper()}"
    )
    assert upper.status_code == 200


async def test_another_users_workspace_is_indistinguishable_from_an_unknown_one(
    users: TwoUsers,
) -> None:
    foreign = await users.alice.client.get(f"/api/v1/_test/workspaces/{users.bob.workspace_id}")
    unknown = await users.alice.client.get(f"/api/v1/_test/workspaces/{uuid.uuid4()}")

    assert foreign.status_code == unknown.status_code == 404
    assert _without_request_id(foreign) == _without_request_id(unknown)
    assert _without_request_id(foreign) == {
        "code": "not_found",
        "message": "The requested resource was not found.",
        "details": None,
    }
    assert users.bob.workspace_id not in foreign.text
    # And the other way round.
    reverse = await users.bob.client.get(f"/api/v1/_test/workspaces/{users.alice.workspace_id}")
    assert reverse.status_code == 404


@pytest.mark.parametrize(
    "identifier",
    [
        "not-a-uuid",
        "0",
        "%27%20OR%201%3D1--",  # SQL-looking text, percent-encoded in the path
        "00000000-0000-0000-0000-000000000000",
        "x" * 300,
    ],
)
async def test_manipulated_identifiers_are_not_found_and_never_echoed(
    users: TwoUsers, identifier: str
) -> None:
    response = await users.alice.client.get(f"/api/v1/_test/workspaces/{identifier}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
    # Nothing of the identifier comes back (the random request ID is left out of the check).
    echoed = str(_without_request_id(response))
    assert "OR 1=1" not in echoed
    assert identifier not in echoed


async def test_a_bobs_workspace_id_with_alices_user_id_is_still_not_found(
    users: TwoUsers,
) -> None:
    """Ownership is checked against the session's user, not anything in the request."""
    response = await users.alice.client.get(
        f"/api/v1/_test/workspaces/{users.bob.workspace_id}",
        params={"user_id": users.bob.user_id},
        headers={"X-User-ID": users.bob.user_id},
    )
    assert response.status_code == 404


@pytest.mark.parametrize("path_id", ["own", "foreign", "malformed"])
async def test_without_a_session_every_identifier_is_401(users: TwoUsers, path_id: str) -> None:
    identifier = {
        "own": users.alice.workspace_id,
        "foreign": users.bob.workspace_id,
        "malformed": "not-a-uuid",
    }[path_id]
    response = await users.anonymous.get(f"/api/v1/_test/workspaces/{identifier}")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthenticated"
    assert (await users.anonymous.get("/api/v1/_test/workspace")).status_code == 401


async def test_a_session_that_ended_reaches_no_workspace(users: TwoUsers) -> None:
    client = users.alice.client
    assert (
        await client.post("/api/v1/auth/logout", headers=csrf_headers(client))
    ).status_code == 204
    # The client no longer holds the cookie; replaying the old value does not help either.
    response = await client.get(f"/api/v1/_test/workspaces/{users.alice.workspace_id}")
    assert response.status_code == 401
    assert (await client.get("/api/v1/_test/workspace")).status_code == 401


def test_parse_workspace_id_accepts_only_uuids() -> None:
    value = uuid.uuid4()
    assert parse_workspace_id(str(value)) == value
    assert parse_workspace_id(str(value).upper()) == value
    for bad in ("", "not-a-uuid", "1234", str(value)[:-1], f"{value}x"):
        assert parse_workspace_id(bad) is None


async def test_a_scoped_query_never_returns_another_workspaces_row(
    db_session: AsyncSession,
) -> None:
    """The repository pattern for workspace-owned tables (media, analyses from Phase 3), on a
    temporary table inside the test's rolled-back transaction."""
    probe = Table(
        "workspace_scope_probe",
        MetaData(),
        Column("id", Uuid, primary_key=True),
        Column("workspace_id", Uuid, nullable=False),
        prefixes=["TEMPORARY"],
    )
    connection = await db_session.connection()
    await connection.run_sync(probe.create)
    mine, theirs = uuid.uuid4(), uuid.uuid4()
    own_row, foreign_row = uuid.uuid4(), uuid.uuid4()
    await db_session.execute(
        insert(probe),
        [{"id": own_row, "workspace_id": mine}, {"id": foreign_row, "workspace_id": theirs}],
    )
    scope = WorkspaceScope(workspace_id=mine, user_id=uuid.uuid4())

    def by_id(row_id: uuid.UUID):  # type: ignore[no-untyped-def]
        return select(probe.c.id).where(probe.c.id == row_id, scope.where(probe.c.workspace_id))

    assert await db_session.scalar(by_id(own_row)) == own_row
    assert await db_session.scalar(by_id(foreign_row)) is None
    assert await db_session.scalar(by_id(uuid.uuid4())) is None
    listed = (
        await db_session.scalars(select(probe.c.id).where(scope.where(probe.c.workspace_id)))
    ).all()
    assert listed == [own_row]
