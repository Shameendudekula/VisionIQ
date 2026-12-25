from datetime import timedelta
from http.cookies import SimpleCookie

import pytest
from starlette.datastructures import Headers
from starlette.responses import Response

from visioniq.core.security.cookies import (
    CookiePolicy,
    clear_session_cookies,
    request_cookies,
    set_device_cookie,
    set_session_cookies,
)

DEV = CookiePolicy(secure=False, session_max_age_s=int(timedelta(days=7).total_seconds()))
PROD = CookiePolicy(secure=True, session_max_age_s=int(timedelta(days=7).total_seconds()))


def _set_cookies(response: Response) -> dict[str, str]:
    """name -> raw Set-Cookie header, lower-cased for attribute checks."""
    result: dict[str, str] = {}
    for header in response.headers.getlist("set-cookie"):
        name = header.split("=", 1)[0]
        result[name] = header.lower()
    return result


def _attributes(header: str) -> set[str]:
    return {part.strip().split("=")[0] for part in header.split(";")[1:]}


def test_development_cookie_names_and_attributes() -> None:
    response = Response()
    set_session_cookies(response, DEV, session_token="s" * 43, csrf_token="c")
    cookies = _set_cookies(response)

    session, csrf = cookies["viq_session"], cookies["viq_csrf"]
    assert "httponly" in _attributes(session)
    assert "httponly" not in _attributes(csrf)  # the frontend must read it
    for header in (session, csrf):
        assert "secure" not in _attributes(header)
        assert "samesite=lax" in header
        assert "path=/" in header
        assert "max-age=604800" in header
        assert "domain" not in _attributes(header)
    assert response.headers["cache-control"] == "no-store"


def test_production_cookies_use_the_host_prefix_and_secure() -> None:
    response = Response()
    set_session_cookies(response, PROD, session_token="s" * 43, csrf_token="c")
    cookies = _set_cookies(response)

    assert set(cookies) == {"__Host-viq_session", "__Host-viq_csrf"}
    for header in cookies.values():
        # __Host- requires Secure, Path=/ and no Domain, or browsers drop the cookie.
        assert "secure" in _attributes(header)
        assert "path=/" in header
        assert "domain" not in _attributes(header)


@pytest.mark.parametrize("policy", [DEV, PROD], ids=["development", "production"])
def test_clearing_uses_the_same_attributes_and_expires_immediately(policy: CookiePolicy) -> None:
    response = Response()
    clear_session_cookies(response, policy)
    cookies = _set_cookies(response)

    assert set(cookies) == {policy.session_name, policy.csrf_name}
    for header in cookies.values():
        assert "max-age=0" in header
        assert "path=/" in header
        assert "samesite=lax" in header
        assert ("secure" in _attributes(header)) is policy.secure
    assert "httponly" in _attributes(cookies[policy.session_name])
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("policy", [DEV, PROD], ids=["development", "production"])
def test_device_cookie_is_httponly_strict_and_lasts_30_days(policy: CookiePolicy) -> None:
    response = Response()
    set_device_cookie(response, policy, "v1.token")
    header = _set_cookies(response)[policy.device_name]

    assert "httponly" in _attributes(header)
    assert "samesite=strict" in header
    assert "max-age=2592000" in header
    assert ("secure" in _attributes(header)) is policy.secure
    assert policy.device_name == ("__Host-viq_device" if policy.secure else "viq_device")


def test_cookies_are_read_from_every_cookie_header() -> None:
    headers = Headers(raw=[(b"cookie", b"viq_session=abc"), (b"cookie", b"viq_csrf=def; x=1")])

    assert request_cookies(headers) == {"viq_session": "abc", "viq_csrf": "def", "x": "1"}


def test_set_cookie_headers_parse_as_valid_cookies() -> None:
    response = Response()
    set_session_cookies(response, PROD, session_token="tok", csrf_token="v1.a.b")
    parsed = SimpleCookie()
    for header in response.headers.getlist("set-cookie"):
        parsed.load(header)

    assert parsed["__Host-viq_csrf"].value == "v1.a.b"
