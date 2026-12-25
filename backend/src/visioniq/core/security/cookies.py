"""Session, CSRF and device cookies (ADR-0006, docs/security.md#cookies).

| Cookie  | HttpOnly | SameSite | Lifetime          | Purpose                                    |
|---------|----------|----------|-------------------|--------------------------------------------|
| session | yes      | Lax      | session lifetime  | opaque session token                       |
| csrf    | no       | Lax      | session lifetime  | read by the frontend, echoed in a header   |
| device  | yes      | Strict   | 30 days           | login rate-limit partition (not auth)      |

With ``Secure`` (production) every name carries the ``__Host-`` prefix, which browsers only
accept with ``Secure``, ``Path=/`` and no ``Domain`` — so a sibling subdomain can neither set nor
shadow these cookies.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import timedelta
from typing import Final

from starlette.datastructures import Headers
from starlette.requests import cookie_parser
from starlette.responses import Response

from visioniq.core.config import Settings

SESSION_COOKIE: Final = "viq_session"
CSRF_COOKIE: Final = "viq_csrf"
DEVICE_COOKIE: Final = "viq_device"
HOST_PREFIX: Final = "__Host-"
DEVICE_COOKIE_LIFETIME: Final = timedelta(days=30)


@dataclass(frozen=True, slots=True)
class CookiePolicy:
    secure: bool
    session_max_age_s: int

    @classmethod
    def from_settings(cls, settings: Settings) -> "CookiePolicy":
        return cls(
            secure=settings.cookie_secure,
            session_max_age_s=int(settings.session_lifetime.total_seconds()),
        )

    def _name(self, base: str) -> str:
        return f"{HOST_PREFIX}{base}" if self.secure else base

    @property
    def session_name(self) -> str:
        return self._name(SESSION_COOKIE)

    @property
    def csrf_name(self) -> str:
        return self._name(CSRF_COOKIE)

    @property
    def device_name(self) -> str:
        return self._name(DEVICE_COOKIE)


def no_store(response: Response) -> None:
    """Responses that set or clear credentials must never be cached by any intermediary."""
    response.headers["Cache-Control"] = "no-store"


def set_session_cookies(
    response: Response, policy: CookiePolicy, *, session_token: str, csrf_token: str
) -> None:
    response.set_cookie(
        policy.session_name,
        session_token,
        max_age=policy.session_max_age_s,
        path="/",
        secure=policy.secure,
        httponly=True,
        samesite="lax",
    )
    set_csrf_cookie(response, policy, csrf_token)


def set_csrf_cookie(response: Response, policy: CookiePolicy, csrf_token: str) -> None:
    """The CSRF cookie alone (``GET /auth/me`` re-issues it for a valid session)."""
    response.set_cookie(
        policy.csrf_name,
        csrf_token,
        max_age=policy.session_max_age_s,
        path="/",
        secure=policy.secure,
        httponly=False,  # the frontend reads it and sends it back in X-CSRF-Token
        samesite="lax",
    )
    no_store(response)


def clear_session_cookies(response: Response, policy: CookiePolicy) -> None:
    """Expire both cookies with exactly the attributes they were set with."""
    response.delete_cookie(
        policy.session_name, path="/", secure=policy.secure, httponly=True, samesite="lax"
    )
    response.delete_cookie(
        policy.csrf_name, path="/", secure=policy.secure, httponly=False, samesite="lax"
    )
    no_store(response)


def set_device_cookie(response: Response, policy: CookiePolicy, device_token: str) -> None:
    response.set_cookie(
        policy.device_name,
        device_token,
        max_age=int(DEVICE_COOKIE_LIFETIME.total_seconds()),
        path="/",
        secure=policy.secure,
        httponly=True,
        samesite="strict",
    )
    no_store(response)


def request_cookies(headers: Headers) -> dict[str, str]:
    """Cookies from all ``Cookie`` headers (HTTP/2 may split them)."""
    values: Iterable[str] = headers.getlist("cookie")
    return cookie_parser("; ".join(values))
