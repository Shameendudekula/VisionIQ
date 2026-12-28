"""CSRF protection: Origin validation plus a session-bound HMAC token (docs/security.md#csrf).

Every state-changing request (any method except GET, HEAD, OPTIONS) must:

1. carry exactly one ``Origin`` header that exactly matches an allowed origin (a missing Origin,
   ``null`` or a look-alike is rejected), and not be marked ``Sec-Fetch-Site: cross-site``;
2. if it carries a session cookie, also carry ``X-CSRF-Token`` equal to the CSRF cookie and valid
   for *that* session:
   ``v1.<nonce>.<HMAC(csrf key, "csrf" | "v1" | sha256(session token) | nonce)>``.

Login and registration create a new session, so they need only step 1 (a cross-site HTML form
cannot send JSON or a same-origin Origin header). Since Phase 2.3 the same holds for email
verification and resending it (P4): they act on an emailed token or an address, never on a
session. CORS does not stop CSRF: the CORS middleware
only omits response headers, so a cross-site form POST would otherwise still run.
"""

import base64
import binascii
import hmac
import re
import secrets
from collections.abc import Iterable
from typing import Final

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from visioniq.core.errors import CsrfError, error_response, request_id_from_scope_state
from visioniq.core.logging import get_logger
from visioniq.core.security.cookies import CookiePolicy, request_cookies
from visioniq.core.security.direct_upload import STATE_FLAG as DIRECT_UPLOAD_FLAG
from visioniq.core.security.keys import hmac_sha256
from visioniq.core.security.session_tokens import session_token_hash_from_cookie

logger = get_logger(__name__)

CSRF_HEADER: Final = "X-CSRF-Token"
CSRF_TOKEN_MAX_LENGTH: Final = 128
SAFE_METHODS: Final = frozenset({"GET", "HEAD", "OPTIONS"})
# Pre-session endpoints: Origin check only (they replace any existing session).
PRE_SESSION_PATHS: Final = frozenset(
    {
        "/api/v1/auth/login",
        "/api/v1/auth/register",
        "/api/v1/auth/verify-email",
        "/api/v1/auth/resend-verification",
    }
)
_VERSION: Final = "v1"
_NONCE_BYTES: Final = 16
_B64URL = re.compile(r"[A-Za-z0-9_-]+")


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes | None:
    """Strict base64url: only the canonical encoding is accepted (the last character's unused
    bits must be zero), so every token has exactly one valid spelling."""
    if not _B64URL.fullmatch(text):  # b64decode would silently skip foreign characters
        return None
    try:
        decoded = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (binascii.Error, ValueError):
        return None
    return decoded if _b64(decoded) == text else None


def _mac(key: bytes, session_token_hash: bytes, nonce: bytes) -> bytes:
    return hmac_sha256(key, b"csrf", _VERSION.encode(), session_token_hash, nonce)


def issue_csrf_token(key: bytes, session_token_hash: bytes) -> str:
    nonce = secrets.token_bytes(_NONCE_BYTES)
    return f"{_VERSION}.{_b64(nonce)}.{_b64(_mac(key, session_token_hash, nonce))}"


def verify_csrf_token(key: bytes, session_token_hash: bytes, token: str) -> bool:
    if len(token) > CSRF_TOKEN_MAX_LENGTH:
        return False
    version, _, rest = token.partition(".")
    encoded_nonce, _, encoded_mac = rest.partition(".")
    if version != _VERSION or not encoded_nonce or not encoded_mac:
        return False
    nonce, mac = _unb64(encoded_nonce), _unb64(encoded_mac)
    if nonce is None or mac is None or len(nonce) != _NONCE_BYTES:
        return False
    return hmac.compare_digest(mac, _mac(key, session_token_hash, nonce))


class CsrfMiddleware:
    """Pure ASGI middleware (no body buffering). Rejections use the standard error envelope."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        csrf_key: bytes,
        allowed_origins: Iterable[str],
        cookie_policy: CookiePolicy,
        pre_session_paths: frozenset[str] = PRE_SESSION_PATHS,
    ) -> None:
        self.app = app
        self._key = csrf_key
        self._allowed_origins = frozenset(allowed_origins)
        self._cookie_policy = cookie_policy
        self._pre_session_paths = pre_session_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] in SAFE_METHODS
            # A direct upload: its single-use ticket and Origin were checked already, and it
            # carries no cookies (visioniq.core.security.direct_upload).
            or scope.get("state", {}).get(DIRECT_UPLOAD_FLAG) is True
        ):
            await self.app(scope, receive, send)
            return
        reason = self._rejection_reason(scope)
        if reason is None:
            await self.app(scope, receive, send)
            return
        logger.info("csrf_rejected", reason=reason, method=scope["method"], path=scope["path"])
        error = CsrfError()
        response = error_response(
            status_code=error.status_code,
            code=error.code,
            message=error.message,
            request_id=request_id_from_scope_state(scope.get("state")),
        )
        await response(scope, receive, send)

    def _rejection_reason(self, scope: Scope) -> str | None:
        headers = Headers(scope=scope)
        origins = headers.getlist("origin")
        if len(origins) != 1:
            return "origin_missing" if not origins else "origin_ambiguous"
        if origins[0] not in self._allowed_origins:
            return "origin_not_allowed"
        if headers.get("sec-fetch-site") == "cross-site":
            return "cross_site"
        if scope["path"] in self._pre_session_paths:
            return None

        cookies = request_cookies(headers)
        session_hash = session_token_hash_from_cookie(cookies.get(self._cookie_policy.session_name))
        if session_hash is None:
            return None  # no (valid) session: the request cannot act as anyone
        tokens = headers.getlist(CSRF_HEADER)
        if len(tokens) != 1 or not tokens[0]:
            return "token_missing"
        token = tokens[0]
        cookie_token = cookies.get(self._cookie_policy.csrf_name, "")
        if len(token) > CSRF_TOKEN_MAX_LENGTH or not hmac.compare_digest(
            token.encode(), cookie_token.encode()
        ):
            return "token_mismatch"
        if not verify_csrf_token(self._key, session_hash, token):
            return "token_invalid"
        return None
