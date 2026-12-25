"""Verification email composition and provider-neutral senders (ADR-0010; P11, P12).

- **Plain text only** (P11). The link is built only from ``VISIONIQ_PUBLIC_APP_URL``
  (``…/verify-email#token=…``), never from a request, and the token travels in the URL fragment,
  which browsers never send to any server. The recipient has passed email validation (ASCII, no
  CR/LF), and the subject is fixed, so no header can be injected.
- Senders implement :class:`EmailSender`:

  | backend  | use                    | delivery boundary                                |
  |----------|------------------------|--------------------------------------------------|
  | ``smtp`` | production, Mailpit    | SMTP acceptance, via the supervised child process |
  | ``file`` | development only (P12) | an owner-only ``.eml`` file; refused in production |
  | ``memory`` | tests only           | an in-process list; refused outside tests        |

SMTP acceptance is where the outbox's responsibility ends; it does not guarantee inbox delivery.
"""

import json
import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email import policy
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path
from typing import Final, Protocol

from visioniq.core.config import Environment, Settings, parse_sender_address
from visioniq.modules.notifications.deadline import DispatchTiming, SendDeadline
from visioniq.modules.notifications.results import SendOutcome, SendResult
from visioniq.modules.notifications.supervisor import (
    MAX_PAYLOAD_BYTES,
    SMTP_CHILD_COMMAND,
    classify,
    run_smtp_child,
)

VERIFICATION_SUBJECT: Final = "Verify your email address for VisionIQ"
_BODY: Final = """Welcome to VisionIQ!

Open the link below to verify your email address and choose a password
for your workspace.

{link}

This link works once and expires in 24 hours. Keep it private.
If you did not request a VisionIQ account, you can ignore this email.

VisionIQ
This is an automatic message. Please do not reply.
"""


@dataclass(frozen=True, slots=True)
class OutgoingEmail:
    """A complete RFC 5322 message. ``repr`` hides the message, which contains the link."""

    mail_from: str
    rcpt_to: str
    message: str = field(repr=False)


class EmailSender(Protocol):
    def send(self, email: OutgoingEmail, deadline: SendDeadline) -> SendResult: ...


def sender_address(email_from: str) -> str:
    """The bare address of ``VISIONIQ_EMAIL_FROM`` (used as the envelope sender)."""
    return parse_sender_address(email_from)


def verification_link(public_app_url: str, token: str) -> str:
    return f"{public_app_url}/verify-email#token={token}"


def compose_verification_email(
    *, to: str, token: str, public_app_url: str, email_from: str, reset: bool = False
) -> OutgoingEmail:
    mail_from = sender_address(email_from)
    message = EmailMessage(policy=policy.SMTP)  # CRLF line endings
    message["From"] = email_from
    message["To"] = to
    message["Subject"] = "Reset your VisionIQ password" if reset else VERIFICATION_SUBJECT
    message["Date"] = formatdate(usegmt=True)
    message["Message-ID"] = make_msgid(domain=mail_from.rpartition("@")[2])
    message["Auto-Submitted"] = "auto-generated"
    # 7bit: the link stays on one line (no quoted-printable soft breaks inside it).
    message.set_content(
        (
            f"Reset your VisionIQ password here:\n{public_app_url}/reset#token={token}\n"
            "Ignore this message if you did not request a reset.\n\n"
            "VisionIQ\nThis is an automatic message. Please do not reply."
        )
        if reset
        else _BODY.format(link=verification_link(public_app_url, token)),
        charset="us-ascii",
        cte="7bit",
    )
    text = message.as_string()
    if not text.isascii():  # pragma: no cover - every input is ASCII by construction
        raise ValueError("verification email must be ASCII")
    return OutgoingEmail(mail_from=mail_from, rcpt_to=to, message=text)


# ── Senders ───────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class SmtpTransport:
    host: str
    port: int
    security: str  # starttls | ssl | none
    username: str = ""
    password: str = field(default="", repr=False)


class SmtpSender:
    """Sends through a fresh ``-I -S`` child process per message (see ``supervisor.py``)."""

    def __init__(
        self,
        transport: SmtpTransport,
        *,
        timing: DispatchTiming,
        command: Sequence[str] = SMTP_CHILD_COMMAND,
        env: dict[str, str] | None = None,
    ) -> None:
        self._transport = transport
        self._timing = timing
        self._command = tuple(command)
        self._env = env

    def payload(self, email: OutgoingEmail) -> bytes:
        transport = self._transport
        data = json.dumps(
            {
                "host": transport.host,
                "port": transport.port,
                "security": transport.security,
                "username": transport.username,
                "password": transport.password,
                "helo": email.mail_from.rpartition("@")[2],
                "mail_from": email.mail_from,
                "rcpt_to": email.rcpt_to,
                "message": email.message,
            }
        ).encode("ascii")
        if len(data) > MAX_PAYLOAD_BYTES:
            raise ValueError("SMTP payload exceeds the child's limit")
        return data

    def send(self, email: OutgoingEmail, deadline: SendDeadline) -> SendResult:
        report = run_smtp_child(
            self.payload(email),
            deadline,
            kill_grace_s=self._timing.kill_grace_s,
            command=self._command,
            env=self._env,
        )
        return classify(report)


class FileSender:
    """Development only (refused in production by settings validation and here): writes each
    message to an owner-only ``.eml`` file. The file contains a live verification link."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def send(self, email: OutgoingEmail, deadline: SendDeadline) -> SendResult:
        self._directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        path = self._directory / f"{stamp}-{uuid.uuid4().hex}.eml"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="ascii", newline="") as handle:
            handle.write(email.message)
        return SendResult(SendOutcome.SENT)


class MemorySender:
    """Tests only: records messages instead of sending them."""

    def __init__(self) -> None:
        self.sent: list[OutgoingEmail] = []

    def send(self, email: OutgoingEmail, deadline: SendDeadline) -> SendResult:
        self.sent.append(email)
        return SendResult(SendOutcome.SENT)


def create_sender(settings: Settings, *, timing: DispatchTiming) -> EmailSender:
    if settings.email_backend == "smtp":
        password = settings.smtp_password.get_secret_value() if settings.smtp_password else ""
        return SmtpSender(
            SmtpTransport(
                host=settings.smtp_host,
                port=settings.smtp_port,
                security=settings.smtp_security,
                username=settings.smtp_username,
                password=password,
            ),
            timing=timing,
        )
    if settings.environment is Environment.PRODUCTION:  # pragma: no cover - settings refuse it
        raise ValueError("only the smtp email backend is allowed in production")
    if settings.email_backend == "file":
        return FileSender(settings.email_file_dir)
    return MemorySender()
