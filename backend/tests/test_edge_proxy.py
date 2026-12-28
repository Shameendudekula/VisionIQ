"""The attested edge proxy (cloud deployments behind Vercel; ``VISIONIQ_EDGE_PROXY_SECRET``).

Pins: the client address comes from ``X-Real-IP`` only on requests that carry the exact shared
secret; anything else is "bypassed" (production then refuses login before any work); with the
secret configured, HTTP requests that skipped the edge are refused except health probes and the
WebSocket handshake; production accepts the edge secret instead of fixed proxy addresses but not
both, and refuses a short secret; nothing changes when it is not configured.
"""

import ipaddress
from pathlib import Path

import pytest
from pydantic import ValidationError
from starlette.datastructures import Headers

from tests.conftest import (
    ALLOWED_ORIGIN,
    TEST_TRUSTED_PROXY,
    make_production_settings,
    make_settings,
    running_client,
)
from visioniq.core.security.client_address import (
    EDGE_SECRET_HEADER,
    ClientAddress,
    ClientIpUnavailable,
    EdgeProxy,
    TrustedProxies,
    resolve_client_address,
)
from visioniq.main import create_app

SECRET = "s" * 40
EDGE = EdgeProxy(SECRET)
CLIENT = "203.0.113.9"


def _scope(headers: list[tuple[str, str]], peer: str = "100.100.0.7") -> dict[str, object]:
    return {
        "type": "http",
        "client": (peer, 40000),
        "headers": [(k.encode(), v.encode()) for k, v in headers],
    }


def _resolve(headers: list[tuple[str, str]]) -> ClientAddress:
    return resolve_client_address(_scope(headers), TrustedProxies([]), EDGE)


def test_an_attested_request_uses_the_edges_client_address() -> None:
    address = _resolve([(EDGE_SECRET_HEADER, SECRET), ("x-real-ip", CLIENT)])
    assert address == ClientAddress(ip=ipaddress.ip_address(CLIENT))


@pytest.mark.parametrize(
    ("headers", "reason"),
    [
        ([("x-real-ip", CLIENT)], ClientIpUnavailable.BYPASSED_PROXY),
        (
            [(EDGE_SECRET_HEADER, "wrong"), ("x-real-ip", CLIENT)],
            ClientIpUnavailable.BYPASSED_PROXY,
        ),
        (
            [(EDGE_SECRET_HEADER, SECRET), (EDGE_SECRET_HEADER, SECRET), ("x-real-ip", CLIENT)],
            ClientIpUnavailable.BYPASSED_PROXY,
        ),
        ([(EDGE_SECRET_HEADER, SECRET)], ClientIpUnavailable.FORWARDED_MISSING),
        (
            [(EDGE_SECRET_HEADER, SECRET), ("x-real-ip", "not-an-ip")],
            ClientIpUnavailable.FORWARDED_INVALID,
        ),
        (
            [(EDGE_SECRET_HEADER, SECRET), ("x-real-ip", CLIENT), ("x-real-ip", "198.51.100.1")],
            ClientIpUnavailable.FORWARDED_INVALID,
        ),
        (
            [(EDGE_SECRET_HEADER, SECRET), ("x-real-ip", "0.0.0.0")],
            ClientIpUnavailable.FORWARDED_INVALID,
        ),
    ],
)
def test_unattested_or_malformed_requests_have_no_address(
    headers: list[tuple[str, str]], reason: ClientIpUnavailable
) -> None:
    assert _resolve(headers) == ClientAddress(None, reason)


def test_x_forwarded_for_is_never_consulted_in_edge_mode() -> None:
    address = _resolve([(EDGE_SECRET_HEADER, SECRET), ("x-forwarded-for", CLIENT)])
    assert address.unavailable_reason is ClientIpUnavailable.FORWARDED_MISSING


def test_without_an_edge_the_trusted_proxy_rules_are_unchanged() -> None:
    scope = _scope([("x-forwarded-for", CLIENT)], peer=TEST_TRUSTED_PROXY)
    trusted = TrustedProxies([TEST_TRUSTED_PROXY])
    assert resolve_client_address(scope, trusted, EdgeProxy(None)) == resolve_client_address(
        scope, trusted
    )
    assert not EdgeProxy(None).attested(Headers({EDGE_SECRET_HEADER: SECRET}))


def test_production_accepts_the_edge_secret_instead_of_proxy_addresses(tmp_path: Path) -> None:
    edge_only = make_production_settings(tmp_path, trusted_proxies=[], edge_proxy_secret=SECRET)
    assert edge_only.production_problems() == []
    with pytest.raises(ValidationError, match="VISIONIQ_TRUSTED_PROXIES is required"):
        make_production_settings(tmp_path, trusted_proxies=[])
    with pytest.raises(ValidationError, match="not both"):
        make_production_settings(tmp_path, edge_proxy_secret=SECRET)
    with pytest.raises(ValidationError):
        make_settings(tmp_path, edge_proxy_secret="short")


async def test_requests_that_skip_the_edge_are_refused(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path / "media", edge_proxy_secret=SECRET))
    async with running_client(app) as client:
        direct = await client.get("/api/v1/auth/me", headers={"origin": ALLOWED_ORIGIN})
        assert direct.status_code == 403
        assert direct.json()["error"]["code"] == "forbidden"
        forged = await client.get("/api/v1/auth/me", headers={EDGE_SECRET_HEADER: "x" * 40})
        assert forged.status_code == 403
        via_edge = await client.get("/api/v1/auth/me", headers={EDGE_SECRET_HEADER: SECRET})
        assert via_edge.status_code == 401  # reached the application (no session)
        probe = await client.get("/api/v1/health/live")
        assert probe.status_code != 403  # platform probes call the API directly
        assert SECRET not in direct.text


async def test_without_the_secret_nothing_is_refused(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path / "media"))
    async with running_client(app) as client:
        assert (await client.get("/api/v1/auth/me")).status_code == 401
