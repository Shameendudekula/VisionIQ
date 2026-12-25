from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from pydantic import BaseModel

from tests.conftest import (
    ALLOWED_ORIGIN,
    JSON_LOGGING,
    LogReader,
    make_production_settings,
    make_settings,
    running_client,
)
from visioniq.core.config import Settings
from visioniq.core.security.csrf import (
    CSRF_TOKEN_MAX_LENGTH,
    PRE_SESSION_PATHS,
    issue_csrf_token,
    verify_csrf_token,
)
from visioniq.core.security.keys import SecurityKeys
from visioniq.core.security.session_tokens import generate_session_token
from visioniq.main import create_app

KEY = b"k" * 32
SESSION_HASH = b"h" * 32


# ── Token ──────────────────────────────────────────────────────


def test_token_round_trip() -> None:
    token = issue_csrf_token(KEY, SESSION_HASH)

    assert token.startswith("v1.")
    assert verify_csrf_token(KEY, SESSION_HASH, token)
    assert issue_csrf_token(KEY, SESSION_HASH) != token  # fresh nonce each time


def test_token_is_bound_to_its_session_and_key() -> None:
    token = issue_csrf_token(KEY, SESSION_HASH)

    assert not verify_csrf_token(KEY, b"x" * 32, token)
    assert not verify_csrf_token(b"other-key" * 4, SESSION_HASH, token)


def _flip_last(text: str) -> str:
    return text[:-1] + ("A" if text[-1] != "A" else "B")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: "v2" + t[2:],
        lambda t: t.replace(".", "", 1),
        lambda t: t.split(".")[0] + "." + _flip_last(t.split(".")[1]) + "." + t.split(".")[2],
        _flip_last,
        lambda t: t + "A" * CSRF_TOKEN_MAX_LENGTH,
        lambda t: t.split(".")[0] + ".!!!!." + t.split(".")[2],
        lambda t: "v1..",
        lambda t: "",
    ],
    ids=["version", "structure", "nonce", "mac", "oversized", "bad-chars", "empty-parts", "empty"],
)
def test_tampered_or_malformed_tokens_are_rejected(mutate: Callable[[str], str]) -> None:
    assert not verify_csrf_token(KEY, SESSION_HASH, mutate(issue_csrf_token(KEY, SESSION_HASH)))


# ── Middleware ─────────────────────────────────────────────────


class _Body(BaseModel):
    value: int


def _app(settings: Settings) -> FastAPI:
    app = create_app(settings)

    async def change() -> dict[str, bool]:
        return {"ok": True}

    async def json_only(body: _Body) -> dict[str, int]:
        return {"value": body.value}

    app.add_api_route(
        "/api/v1/_test/change", change, methods=["GET", "POST", "PUT", "PATCH", "DELETE"]
    )
    app.add_api_route("/api/v1/_test/json", json_only, methods=["POST"])
    return app


@pytest.fixture
async def http(tmp_path: Path) -> AsyncIterator[httpx.AsyncClient]:
    async with running_client(_app(make_settings(tmp_path))) as client:
        yield client


def _session(settings: Settings, prefix: str = "") -> tuple[str, str]:
    """A session cookie value and its valid CSRF token."""
    token = generate_session_token()
    csrf = issue_csrf_token(SecurityKeys.from_settings(settings).csrf, token.token_hash)
    return token.cookie_value, csrf


def _cookie(session: str, csrf: str, prefix: str = "") -> str:
    return f"{prefix}viq_session={session}; {prefix}viq_csrf={csrf}"


@pytest.mark.parametrize("method", ["GET", "HEAD", "OPTIONS"])
async def test_safe_methods_need_no_origin(http: httpx.AsyncClient, method: str) -> None:
    response = await http.request(method, "/api/v1/_test/change")

    assert response.status_code != 403


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
async def test_state_changing_requests_without_origin_are_rejected(
    http: httpx.AsyncClient, method: str
) -> None:
    response = await http.request(method, "/api/v1/_test/change")

    assert response.status_code == 403
    error = response.json()["error"]
    assert error["code"] == "csrf_failed"
    assert error["request_id"] == response.headers["x-request-id"]


@pytest.mark.parametrize(
    "origin",
    [
        "null",
        "http://evil.example",
        "http://localhost:3000.evil.example",
        "http://localhost:30000",
        "https://localhost:3000",
        "http://localhost:3000/",
        "HTTP://LOCALHOST:3000",
        "",
    ],
)
async def test_unlisted_or_look_alike_origins_are_rejected(
    http: httpx.AsyncClient, origin: str
) -> None:
    response = await http.post("/api/v1/_test/change", headers={"Origin": origin})

    assert response.status_code == 403


async def test_two_origin_headers_are_rejected(http: httpx.AsyncClient) -> None:
    response = await http.post(
        "/api/v1/_test/change",
        headers=[("Origin", ALLOWED_ORIGIN), ("Origin", "http://evil.example")],
    )

    assert response.status_code == 403


async def test_cross_site_fetch_metadata_is_rejected(http: httpx.AsyncClient) -> None:
    response = await http.post(
        "/api/v1/_test/change", headers={"Origin": ALLOWED_ORIGIN, "Sec-Fetch-Site": "cross-site"}
    )

    assert response.status_code == 403


async def test_allowed_origin_without_a_session_passes(http: httpx.AsyncClient) -> None:
    response = await http.post(
        "/api/v1/_test/change", headers={"Origin": ALLOWED_ORIGIN, "Sec-Fetch-Site": "same-origin"}
    )

    assert response.status_code == 200


async def test_session_requests_need_a_matching_valid_token(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    session, csrf = _session(settings)
    _, other_session_csrf = _session(settings)
    base = {"Origin": ALLOWED_ORIGIN, "Cookie": _cookie(session, csrf)}

    async with running_client(_app(settings)) as client:
        missing = await client.post("/api/v1/_test/change", headers=base)
        mismatch = await client.post(
            "/api/v1/_test/change", headers={**base, "X-CSRF-Token": csrf + "x"}
        )
        wrong_session = await client.post(
            "/api/v1/_test/change",
            headers={
                "Origin": ALLOWED_ORIGIN,
                "Cookie": _cookie(session, other_session_csrf),
                "X-CSRF-Token": other_session_csrf,
            },
        )
        valid = await client.post("/api/v1/_test/change", headers={**base, "X-CSRF-Token": csrf})

    assert [r.status_code for r in (missing, mismatch, wrong_session)] == [403, 403, 403]
    assert valid.status_code == 200
    for response in (missing, mismatch, wrong_session):
        assert csrf not in response.text
        assert session not in response.text


async def test_token_from_another_secret_key_is_rejected(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    token = generate_session_token()
    foreign = issue_csrf_token(b"another-deployment-key-material!", token.token_hash)

    async with running_client(_app(settings)) as client:
        response = await client.post(
            "/api/v1/_test/change",
            headers={
                "Origin": ALLOWED_ORIGIN,
                "Cookie": _cookie(token.cookie_value, foreign),
                "X-CSRF-Token": foreign,
            },
        )

    assert response.status_code == 403


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/auth/login",
        "/api/v1/auth/register",
        "/api/v1/auth/verify-email",
        "/api/v1/auth/resend-verification",
    ],
)
async def test_pre_session_paths_need_only_the_origin(tmp_path: Path, path: str) -> None:
    settings = make_settings(tmp_path)
    session, csrf = _session(settings)

    async with running_client(_app(settings)) as client:
        # A session cookie without the CSRF header: passes CSRF (it reaches the real route,
        # which rejects the empty body as a validation error).
        allowed = await client.post(
            path, headers={"Origin": ALLOWED_ORIGIN, "Cookie": _cookie(session, csrf)}
        )
        no_origin = await client.post(path)
        trailing_slash = await client.post(
            path + "/", headers={"Origin": ALLOWED_ORIGIN, "Cookie": _cookie(session, csrf)}
        )

    assert allowed.status_code == 422
    assert allowed.json()["error"]["code"] == "validation_error"
    assert no_origin.status_code == 403
    assert no_origin.json()["error"]["code"] == "csrf_failed"
    assert trailing_slash.status_code == 403  # exact path match only
    assert trailing_slash.json()["error"]["code"] == "csrf_failed"


def test_pre_session_paths_are_exactly_the_four_session_less_auth_endpoints() -> None:
    assert {
        "/api/v1/auth/login",
        "/api/v1/auth/register",
        "/api/v1/auth/verify-email",
        "/api/v1/auth/resend-verification",
    } == PRE_SESSION_PATHS


async def test_malformed_session_cookie_counts_as_no_session(http: httpx.AsyncClient) -> None:
    response = await http.post(
        "/api/v1/_test/change",
        headers={"Origin": ALLOWED_ORIGIN, "Cookie": "viq_session=not-a-token"},
    )

    assert response.status_code == 200


async def test_production_reads_only_host_prefixed_cookies(tmp_path: Path) -> None:
    settings = make_production_settings(tmp_path)
    session, csrf = _session(settings)
    origin = settings.cors_origins[0]

    async with running_client(_app(settings)) as client:
        no_token = await client.post(
            "/api/v1/_test/change",
            headers={"Origin": origin, "Cookie": _cookie(session, csrf, "__Host-")},
        )
        valid = await client.post(
            "/api/v1/_test/change",
            headers={
                "Origin": origin,
                "Cookie": _cookie(session, csrf, "__Host-"),
                "X-CSRF-Token": csrf,
            },
        )

    assert no_token.status_code == 403
    assert valid.status_code == 200


async def test_cors_preflight_allows_the_csrf_header(http: httpx.AsyncClient) -> None:
    response = await http.options(
        "/api/v1/_test/change",
        headers={
            "Origin": ALLOWED_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-csrf-token, content-type",
        },
    )

    assert response.status_code == 200
    assert "x-csrf-token" in response.headers["access-control-allow-headers"].lower()


async def test_json_endpoints_reject_form_style_bodies(http: httpx.AsyncClient) -> None:
    response = await http.post(
        "/api/v1/_test/json",
        content=b'{"value": 1}',
        headers={"Origin": ALLOWED_ORIGIN, "Content-Type": "text/plain"},
    )

    assert response.status_code == 422


async def test_rejections_are_logged_with_a_reason_but_never_the_token(
    tmp_path: Path, json_logs: LogReader
) -> None:
    settings = make_settings(tmp_path, **JSON_LOGGING)
    session, csrf = _session(settings)

    async with running_client(_app(settings)) as client:
        await client.post(
            "/api/v1/_test/change",
            headers={
                "Origin": ALLOWED_ORIGIN,
                "Cookie": _cookie(session, csrf),
                "X-CSRF-Token": csrf + "x",
            },
        )

    logs = json_logs()
    rejected = [entry for entry in logs if entry["event"] == "csrf_rejected"]
    assert [entry["reason"] for entry in rejected] == ["token_mismatch"]
    assert csrf not in str(logs)
    assert session not in str(logs)


def test_base64_of_an_impossible_length_is_rejected() -> None:
    nonce_ok, mac = issue_csrf_token(KEY, SESSION_HASH).split(".")[1:]
    assert nonce_ok

    assert not verify_csrf_token(KEY, SESSION_HASH, f"v1.AAAAA.{mac}")
