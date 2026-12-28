"""Direct uploads (visioniq.core.security.direct_upload): a single-use ticket obtained through the
edge lets one upload go straight to the API's own address, bypassing the edge proxy's limits.

The app runs as in the cloud: the edge secret is set, so every ordinary request must carry it.
The upload itself is sent like a browser on the web origin would send it to another site: no
cookies, ``Sec-Fetch-Site: cross-site``, no edge header.
"""

import io
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from PIL import Image

from tests.auth_support import csrf_headers, sql
from tests.conftest import ALLOWED_ORIGIN
from tests.test_live import LiveApp, live_app, live_overrides  # noqa: F401 - fixtures
from visioniq.core.security.direct_upload import TICKET_HEADER

pytestmark = pytest.mark.integration

EDGE_SECRET = "d" * 40
ENABLED = {"direct_upload_enabled": True, "edge_proxy_secret": EDGE_SECRET}
EDGE = {"x-visioniq-edge": EDGE_SECRET, "x-real-ip": "203.0.113.10"}


def _png(colour: tuple[int, int, int] = (10, 120, 200)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (40, 30), colour).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
async def edge_app(live_app: LiveApp) -> LiveApp:  # noqa: F811
    live_app.client.headers.update(EDGE)  # the browser's requests through the edge
    await live_app.sign_in("uploader@example.com")
    return live_app


@pytest.fixture
async def direct(live_app: LiveApp) -> AsyncIterator[httpx.AsyncClient]:  # noqa: F811
    """The browser talking to the API's own address: no cookies, no edge header."""
    transport = httpx.ASGITransport(app=live_app.app, client=("198.51.100.20", 5000))
    async with httpx.AsyncClient(transport=transport, base_url="https://api.example") as client:
        yield client


def _cross_site(**extra: str) -> dict[str, str]:
    return {"origin": ALLOWED_ORIGIN, "sec-fetch-site": "cross-site", **extra}


async def _ticket(app: LiveApp, endpoint: str = "/media/images") -> str:
    response = await app.client.post(
        "/api/v1/media/upload-ticket",
        json={"endpoint": endpoint},
        headers=csrf_headers(app.client),
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["path"] == "/direct" + endpoint
    assert body["expires_in"] == 120
    assert response.headers["cache-control"] == "no-store"
    ticket: str = body["ticket"]
    return ticket


async def _upload(
    client: httpx.AsyncClient,
    ticket: str | None,
    path: str = "/api/v1/direct/media/images",
    **headers: str,
) -> httpx.Response:
    extra = {TICKET_HEADER: ticket} if ticket is not None else {}
    return await client.post(
        path,
        files={"file": ("photo.png", _png(), "image/png")},
        headers={**_cross_site(), **extra, **headers},
    )


@pytest.mark.parametrize("live_overrides", [ENABLED])
async def test_a_ticket_lets_one_upload_reach_the_api_directly(
    edge_app: LiveApp, direct: httpx.AsyncClient
) -> None:
    ticket = await _ticket(edge_app)
    response = await _upload(direct, ticket)
    assert response.status_code == 201, response.text
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    media_id = response.json()["id"]
    # Stored in the uploader's own workspace, visible through the edge like any upload.
    (owner,) = sql(
        "SELECT u.email FROM media_assets m JOIN workspaces w ON w.id = m.workspace_id "
        "JOIN users u ON u.id = w.owner_id WHERE m.id = :id",
        id=media_id,
    )[0]
    assert owner == "uploader@example.com"
    listed = await edge_app.client.get("/api/v1/media/images")
    assert [m["id"] for m in listed.json()] == [media_id]

    # Single use: the same ticket never works twice.
    replay = await _upload(direct, ticket)
    assert replay.status_code == 401
    assert replay.json()["error"]["code"] == "upload_ticket_invalid"
    assert replay.headers["access-control-allow-origin"] == ALLOWED_ORIGIN


@pytest.mark.parametrize("live_overrides", [ENABLED])
async def test_without_the_edge_or_a_ticket_nothing_is_accepted(
    edge_app: LiveApp, direct: httpx.AsyncClient
) -> None:
    # The ordinary endpoint at the API's own address: refused by the edge check.
    plain = await direct.post(
        "/api/v1/media/images",
        files={"file": ("photo.png", _png(), "image/png")},
        headers=_cross_site(),
    )
    assert plain.status_code == 403
    for ticket in (None, "", "forged-ticket", "x" * 200):
        refused = await _upload(direct, ticket)
        assert refused.status_code == 401, ticket
    # Two ticket headers are ambiguous: refused, and neither is spent.
    ticket = await _ticket(edge_app)
    doubled = await direct.post(
        "/api/v1/direct/media/images",
        files={"file": ("photo.png", _png(), "image/png")},
        headers=[*_cross_site().items(), (TICKET_HEADER, ticket), (TICKET_HEADER, ticket)],
    )
    assert doubled.status_code == 401
    assert (await _upload(direct, ticket)).status_code == 201
    assert sql("SELECT count(*) FROM media_assets") == [(1,)]


@pytest.mark.parametrize("live_overrides", [ENABLED])
@pytest.mark.parametrize(
    "origin", [None, "https://evil.example", f"{ALLOWED_ORIGIN}, https://evil.example"]
)
async def test_only_the_application_origin_may_upload_directly(
    edge_app: LiveApp, direct: httpx.AsyncClient, origin: str | None
) -> None:
    ticket = await _ticket(edge_app)
    headers: dict[str, Any] = {"sec-fetch-site": "cross-site", TICKET_HEADER: ticket}
    if origin is not None:
        headers["origin"] = origin
    response = await direct.post(
        "/api/v1/direct/media/images",
        files={"file": ("photo.png", _png(), "image/png")},
        headers=headers,
    )
    assert response.status_code == 403
    assert "access-control-allow-origin" not in response.headers
    # The refused request did not spend the ticket.
    assert (await _upload(direct, ticket)).status_code == 201


@pytest.mark.parametrize("live_overrides", [ENABLED])
async def test_a_ticket_is_bound_to_its_endpoint(
    edge_app: LiveApp, direct: httpx.AsyncClient
) -> None:
    ticket = await _ticket(edge_app, "/media/containers")
    response = await _upload(direct, ticket)  # to /media/images
    assert response.status_code == 401
    unknown = await _upload(direct, await _ticket(edge_app), "/api/v1/direct/auth/logout")
    assert unknown.status_code == 404
    bad = await edge_app.client.post(
        "/api/v1/media/upload-ticket",
        json={"endpoint": "/auth/logout"},
        headers=csrf_headers(edge_app.client),
    )
    assert bad.status_code == 422


@pytest.mark.parametrize("live_overrides", [ENABLED])
async def test_a_signed_out_session_cannot_use_its_ticket(
    edge_app: LiveApp, direct: httpx.AsyncClient
) -> None:
    ticket = await _ticket(edge_app)
    logout = await edge_app.client.post(
        "/api/v1/auth/logout", headers=csrf_headers(edge_app.client)
    )
    assert logout.status_code in (200, 204)
    response = await _upload(direct, ticket)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthenticated"
    assert sql("SELECT count(*) FROM media_assets") == [(0,)]


@pytest.mark.parametrize("live_overrides", [ENABLED])
async def test_tickets_need_a_session_and_the_csrf_token(edge_app: LiveApp) -> None:
    no_token = await edge_app.client.post(
        "/api/v1/media/upload-ticket",
        json={"endpoint": "/media/images"},
        headers={"origin": ALLOWED_ORIGIN},
    )
    assert no_token.status_code == 403
    edge_app.client.cookies.clear()
    anonymous = await edge_app.client.post(
        "/api/v1/media/upload-ticket",
        json={"endpoint": "/media/images"},
        headers={"origin": ALLOWED_ORIGIN},
    )
    assert anonymous.status_code == 401


@pytest.mark.parametrize("live_overrides", [ENABLED])
async def test_upload_limits_still_apply_to_direct_uploads(
    edge_app: LiveApp, direct: httpx.AsyncClient
) -> None:
    ticket = await _ticket(edge_app)
    too_big = await direct.post(
        "/api/v1/direct/media/images",
        content=b"\0" * (22 * 1024 * 1024),
        headers={
            **_cross_site(),
            TICKET_HEADER: ticket,
            "content-type": "multipart/form-data; boundary=x",
        },
    )
    assert too_big.status_code == 413
    ticket = await _ticket(edge_app)
    not_an_image = await direct.post(
        "/api/v1/direct/media/images",
        files={"file": ("x.png", b"not an image", "image/png")},
        headers={**_cross_site(), TICKET_HEADER: ticket},
    )
    assert not_an_image.status_code in (415, 422)
    assert sql("SELECT count(*) FROM media_assets") == [(0,)]


@pytest.mark.parametrize("live_overrides", [ENABLED])
async def test_the_browser_preflight_is_answered(
    edge_app: LiveApp, direct: httpx.AsyncClient
) -> None:
    response = await direct.options(
        "/api/v1/direct/media/containers",
        headers={
            "origin": ALLOWED_ORIGIN,
            "access-control-request-method": "POST",
            "access-control-request-headers": "content-type,content-disposition," + TICKET_HEADER,
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    assert TICKET_HEADER in response.headers["access-control-allow-headers"].lower()
    foreign = await direct.options(
        "/api/v1/direct/media/containers",
        headers={"origin": "https://evil.example", "access-control-request-method": "POST"},
    )
    assert foreign.status_code == 403


async def test_direct_uploads_are_off_by_default(
    live_app: LiveApp,  # noqa: F811
) -> None:
    await live_app.sign_in()
    ticket = await live_app.client.post(
        "/api/v1/media/upload-ticket",
        json={"endpoint": "/media/images"},
        headers=csrf_headers(live_app.client),
    )
    assert ticket.status_code == 404
    response = await live_app.client.post(
        "/api/v1/direct/media/images",
        files={"file": ("photo.png", _png(), "image/png")},
        headers={**csrf_headers(live_app.client), TICKET_HEADER: "anything"},
    )
    assert response.status_code == 404
