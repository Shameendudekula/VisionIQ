"""Invitations for invitation-only registration (``VISIONIQ_REGISTRATION_INVITE_ONLY``).

An invitation is a signed, expiring token bound to one email address:
``v1.<expires unix>.<nonce>.<HMAC-SHA256(VISIONIQ_INVITE_SECRET, address, expiry, nonce)>``.
The address itself is not in the token. ``POST /auth/register`` checks it before any rate-limit
reservation, database access or email, so an uninvited request costs one HMAC and sends nothing.

No table is needed. An invitation only lets its address start registration, and registration
still needs the emailed verification link, so a forwarded invitation is useless without access
to that mailbox. An address that already has an account gets no email, as before. Rotating the
secret withdraws every invitation not yet used; existing accounts are unaffected.

Issue one (prints the link only, never the secret)::

    python -m visioniq.core.security.invites --email reviewer@example.org --days 14

The secret comes from ``--parameters-file`` (the private Azure parameters file, value
``parameters.inviteSecret.value``), ``--secret-file`` or ``VISIONIQ_INVITE_SECRET``. The link's
origin comes from ``--app-url`` or ``VISIONIQ_PUBLIC_APP_URL``.
"""

import argparse
import base64
import enum
import hmac
import json
import os
import re
import secrets
import sys
import time
from pathlib import Path
from typing import Final
from urllib.parse import urlencode

from visioniq.core.security.keys import hmac_sha256

VERSION: Final = "v1"
MAX_LIFETIME_S: Final = 30 * 86_400
MAX_TOKEN_LENGTH: Final = 128
_NONCE_BYTES: Final = 12
_CLOCK_SKEW_S: Final = 300
_TOKEN: Final = re.compile(r"v1\.([0-9]{1,12})\.([A-Za-z0-9_-]{16})\.([A-Za-z0-9_-]{43})")


class InviteCheck(enum.Enum):
    VALID = "valid"
    INVALID = "invalid"
    EXPIRED = "expired"


def _canonical(email: str) -> str:
    return email.strip().lower()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _mac(secret: bytes, email: str, expires: str, nonce: str) -> str:
    return _b64(
        hmac_sha256(
            secret,
            b"visioniq-invite",
            VERSION.encode(),
            _canonical(email).encode(),
            expires.encode(),
            nonce.encode(),
        )
    )


def issue_invite(secret: bytes, email: str, *, lifetime_s: int, now: float | None = None) -> str:
    if not 60 <= lifetime_s <= MAX_LIFETIME_S:
        raise ValueError(f"lifetime must be between 60 s and {MAX_LIFETIME_S} s")
    if not _canonical(email):
        raise ValueError("an invitation needs an email address")
    expires = str(int(now if now is not None else time.time()) + lifetime_s)
    nonce = _b64(secrets.token_bytes(_NONCE_BYTES))
    return f"{VERSION}.{expires}.{nonce}.{_mac(secret, email, expires, nonce)}"


def check_invite(
    secret: bytes, email: str, token: str | None, *, now: float | None = None
) -> InviteCheck:
    """Constant-time signature check, then expiry. Anything malformed is ``INVALID``."""
    if not token or len(token) > MAX_TOKEN_LENGTH:
        return InviteCheck.INVALID
    match = _TOKEN.fullmatch(token)
    if match is None:
        return InviteCheck.INVALID
    expires, nonce, mac = match.groups()
    if not hmac.compare_digest(mac, _mac(secret, email, expires, nonce)):
        return InviteCheck.INVALID
    current = now if now is not None else time.time()
    if int(expires) > current + MAX_LIFETIME_S + _CLOCK_SKEW_S:
        return InviteCheck.INVALID  # never issued by issue_invite
    if int(expires) <= current:
        return InviteCheck.EXPIRED
    return InviteCheck.VALID


def invite_link(app_url: str, email: str, token: str) -> str:
    # The fragment (#) is never sent to a server: the token stays out of request logs and Referer.
    return f"{app_url.rstrip('/')}/register#{urlencode({'invite': token, 'email': email})}"


def _from_parameters(parser: argparse.ArgumentParser, path: Path) -> str:
    try:
        value = json.loads(path.read_text())["parameters"]["inviteSecret"]["value"]
    except (OSError, ValueError, KeyError, TypeError):
        # Never echo the file: it holds every deployment secret.
        parser.error("cannot read parameters.inviteSecret.value from --parameters-file")
    return value.strip() if isinstance(value, str) else ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Issue a VisionIQ registration invitation.")
    parser.add_argument("--email", required=True)
    parser.add_argument("--days", type=int, default=14, help="valid for 1 to 30 days")
    parser.add_argument("--app-url", default=os.environ.get("VISIONIQ_PUBLIC_APP_URL"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--secret-file", type=Path, help="else VISIONIQ_INVITE_SECRET")
    source.add_argument(
        "--parameters-file", type=Path, help="Azure parameters file holding inviteSecret"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.days <= 30:
        parser.error("--days must be between 1 and 30")
    if not args.app_url or not args.app_url.startswith(("https://", "http://localhost")):
        parser.error("--app-url (or VISIONIQ_PUBLIC_APP_URL) must be the app's https:// origin")
    if args.parameters_file:
        secret = _from_parameters(parser, args.parameters_file)
    elif args.secret_file:
        secret = args.secret_file.read_text().strip()
    else:
        secret = os.environ.get("VISIONIQ_INVITE_SECRET", "")
    if len(secret) < 32:
        parser.error("the invite secret is missing or shorter than 32 characters")
    token = issue_invite(secret.encode(), args.email, lifetime_s=args.days * 86_400)
    print(invite_link(args.app_url, args.email.strip(), token))
    return 0


if __name__ == "__main__":
    sys.exit(main())
