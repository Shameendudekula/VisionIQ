"""Support for dispatcher integration tests (synchronous SQLAlchemy on ``visioniq_test``)."""

import re
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from tests.auth_support import sql
from visioniq.modules.notifications.deadline import DEFAULT_TIMING, DispatchTiming, SendDeadline
from visioniq.modules.notifications.dispatcher import Dispatcher
from visioniq.modules.notifications.email import OutgoingEmail
from visioniq.modules.notifications.results import SendOutcome, SendResult

PUBLIC_APP_URL = "http://localhost:3000"
EMAIL_FROM = "VisionIQ <no-reply@visioniq.example.com>"
SHORT_TIMING = DispatchTiming(lease_s=6, margin_s=2, send_budget_s=3, minimum_budget_s=1)
_TOKEN = re.compile(r"/verify-email#token=([A-Za-z0-9_-]{43})")

SENT = SendResult(SendOutcome.SENT)


def token_in(email: OutgoingEmail) -> str:
    match = _TOKEN.search(email.message)
    assert match, "no verification link in the message"
    return match.group(1)


@dataclass
class ScriptedSender:
    """Records each send and returns scripted results (default: accepted)."""

    results: list[SendResult] = field(default_factory=list)
    on_send: Callable[[OutgoingEmail, SendDeadline], None] | None = None
    calls: list[tuple[OutgoingEmail, SendDeadline]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def send(self, email: OutgoingEmail, deadline: SendDeadline) -> SendResult:
        with self.lock:
            self.calls.append((email, deadline))
        if self.on_send is not None:
            self.on_send(email, deadline)
        with self.lock:
            return self.results.pop(0) if self.results else SENT


@dataclass
class Blocker:
    """A sender hook that blocks the send until released (an SMTP conversation in flight)."""

    started: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)

    def __call__(self, _email: OutgoingEmail, _deadline: SendDeadline) -> None:
        self.started.set()
        assert self.release.wait(20), "blocked send was never released"


def make_dispatcher(
    sessions: sessionmaker[Session], sender: ScriptedSender, timing: DispatchTiming = DEFAULT_TIMING
) -> Dispatcher:
    return Dispatcher(
        sessions=sessions,
        sender=sender,
        public_app_url=PUBLIC_APP_URL,
        email_from=EMAIL_FROM,
        timing=timing,
    )


def new_registration(email: str = "pending@example.com") -> tuple[uuid.UUID, uuid.UUID]:
    """A pending registration with one due event, as the API's register transaction makes."""
    registration_id, event_id = uuid.uuid4(), uuid.uuid4()
    sql(
        "INSERT INTO pending_registrations (id, email, expires_at) "
        "VALUES (:r, :e, now() + interval '7 days')",
        r=registration_id,
        e=email,
    )
    sql(
        "INSERT INTO email_outbox (id, kind, registration_id) "
        "VALUES (:id, 'verify_registration', :r)",
        id=event_id,
        r=registration_id,
    )
    return registration_id, event_id


def event_state(event_id: uuid.UUID) -> dict[str, object]:
    rows = sql(
        "SELECT status, attempts, last_error, lease_token IS NOT NULL AS leased, "
        "sent_at IS NOT NULL AS sent, finished_at IS NOT NULL AS finished, registration_id, "
        "extract(epoch FROM next_attempt_at - clock_timestamp()) AS due_in_s "
        "FROM email_outbox WHERE id = :id",
        id=event_id,
    )
    assert rows, "event not found"
    return dict(rows[0]._mapping)


def token_hashes(registration_id: uuid.UUID | None = None) -> list[bytes]:
    if registration_id is None:
        return [bytes(r[0]) for r in sql("SELECT token_hash FROM email_verification_tokens")]
    return [
        bytes(r[0])
        for r in sql(
            "SELECT token_hash FROM email_verification_tokens WHERE registration_id = :r",
            r=registration_id,
        )
    ]


def engine_of(sessions: sessionmaker[Session]) -> Engine:
    bind = sessions.kw["bind"]
    assert isinstance(bind, Engine)
    return bind
