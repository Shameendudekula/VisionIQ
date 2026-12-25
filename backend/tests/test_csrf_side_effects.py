"""A CSRF-rejected request has no effect at all (B4 review of B3's CSRF recovery).

The frontend retries a request once after ``403 csrf_failed`` (frontend/src/lib/api/client.ts).
That is safe only because the CSRF middleware rejects before any route, dependency, rate limit,
password hash or database write runs, and because nothing else produces ``csrf_failed``. These
tests pin both, on a counting route and on the real state-changing auth endpoints.
"""

import re
from pathlib import Path

import pytest

from tests.auth_support import PASSWORD, AuthApp, csrf_headers, login, sign_up
from tests.conftest import ALLOWED_ORIGIN, BACKEND_ROOT

pytestmark = pytest.mark.integration

EMAIL = "csrf.side.effects@example.com"
FORGED = "v1." + "A" * 22 + "." + "A" * 42 + "Q"
# A construction of the error (raise or assignment), not its class definition.
_CONSTRUCTED = re.compile(r"(?<!class )\bCsrfError\(\s*\)")


@pytest.fixture
async def signed_in(auth_app: AuthApp) -> AuthApp:
    await sign_up(auth_app.client, EMAIL)
    auth_app.client.cookies.clear()
    assert (await login(auth_app.client, EMAIL)).status_code == 200
    auth_app.hasher.started = 0  # count only what the rejected requests would do
    return auth_app


def _rejections(auth_app: AuthApp) -> list[dict[str, str]]:
    session_headers = csrf_headers(auth_app.client)
    return [
        {"Origin": ALLOWED_ORIGIN},  # session cookie, no token
        {"Origin": ALLOWED_ORIGIN, "X-CSRF-Token": FORGED},  # well-formed, wrong MAC
        {**session_headers, "Origin": "https://evil.example"},  # right token, foreign origin
        {"X-CSRF-Token": session_headers["X-CSRF-Token"]},  # right token, no origin
    ]


async def test_a_rejected_request_never_reaches_its_route(signed_in: AuthApp) -> None:
    calls: list[int] = []

    async def change() -> dict[str, bool]:
        calls.append(1)
        return {"ok": True}

    signed_in.app.add_api_route("/api/v1/_test/change", change, methods=["POST"])
    client = signed_in.client

    for headers in _rejections(signed_in):
        response = await client.post("/api/v1/_test/change", headers=headers)
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "csrf_failed"
    assert calls == []

    accepted = await client.post("/api/v1/_test/change", headers=csrf_headers(client))
    assert accepted.status_code == 200
    assert calls == [1]


async def test_a_rejected_password_change_does_nothing(signed_in: AuthApp) -> None:
    client = signed_in.client
    body = {"current_password": PASSWORD, "new_password": "amber harbour compass 17"}

    for headers in _rejections(signed_in):
        response = await client.post("/api/v1/auth/password", json=body, headers=headers)
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "csrf_failed"

    # No Argon2 work ran, the session is still valid and the old password still signs in.
    assert signed_in.hasher.started == 0
    assert (await client.get("/api/v1/auth/me")).status_code == 200
    client.cookies.clear()
    assert (await login(client, EMAIL)).status_code == 200


async def test_a_rejected_profile_change_does_nothing(signed_in: AuthApp) -> None:
    client = signed_in.client
    for headers in _rejections(signed_in):
        response = await client.patch(
            "/api/v1/auth/me", json={"display_name": "Changed"}, headers=headers
        )
        assert response.status_code == 403
    assert (await client.get("/api/v1/auth/me")).json()["user"]["display_name"] == "Ada Lovelace"


def test_only_the_csrf_middleware_produces_csrf_failed() -> None:
    """If a route could answer ``csrf_failed`` after doing work, the frontend's single retry
    could repeat that work. The error is raised in exactly one place, before routing."""
    source = BACKEND_ROOT / "src" / "visioniq"
    raisers = sorted(
        str(path.relative_to(source))
        for path in Path(source).rglob("*.py")
        if _CONSTRUCTED.search(path.read_text(encoding="utf-8"))
    )
    assert raisers == ["core/security/csrf.py"]
    # ...and the error code itself is defined once, on that class.
    defining = sorted(
        str(path.relative_to(source))
        for path in Path(source).rglob("*.py")
        if '"csrf_failed"' in path.read_text(encoding="utf-8")
    )
    assert defining == ["core/errors.py"]
