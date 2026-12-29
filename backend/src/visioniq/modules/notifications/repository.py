"""Dispatcher-side outbox statements (synchronous SQLAlchemy; ADR-0010 §5).

Fencing: every write to a claimed event includes ``lease_token = :mine AND status = 'sending'``.
A dispatcher that lost its lease (expired and reclaimed, or the event was cancelled by
verification or expiry) therefore changes nothing.

Lock order: a transaction that locks both a registration and its event locks the registration
first. The claim and the exhausted-lease update lock events only and wait for nothing else.

Clock: ``clock_timestamp()`` (the actual time of the statement) for lease arithmetic, never
``now()`` (the transaction's start). The budget check reads the clock in a separate,
non-locking statement after every row lock has been acquired (see :func:`lock_for_send`).
"""

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

from sqlalchemy import Update, bindparam, delete, func, select, text, update
from sqlalchemy.orm import Session

from visioniq.modules.identity.models import EmailVerificationToken, PendingRegistration
from visioniq.modules.notifications.health import Backlog
from visioniq.modules.notifications.models import (
    OUTBOX_MAX_ATTEMPTS,
    EmailOutbox,
    OutboxError,
    OutboxStatus,
)

VERIFICATION_TOKEN_TTL: Final = timedelta(hours=24)
FINISHED_EVENT_RETENTION: Final = timedelta(days=30)

# One event per claim: its lease starts only when it is about to be processed, so a slow send
# can never use up the lease of an event claimed alongside it.
CLAIM_SQL: Final = text(
    """
    UPDATE email_outbox
    SET status = 'sending',
        lease_token = gen_random_uuid(),
        lease_expires_at = clock_timestamp() + make_interval(secs => :lease_s),
        attempts = attempts + 1
    WHERE id IN (
        SELECT id FROM email_outbox
        WHERE attempts < :max_attempts
          AND ((status = 'pending' AND next_attempt_at <= clock_timestamp())
               OR (status = 'sending' AND lease_expires_at < clock_timestamp()))
        ORDER BY next_attempt_at, id
        LIMIT 1
        FOR UPDATE SKIP LOCKED
    )
    RETURNING id, registration_id, lease_token, attempts
    """
).bindparams(bindparam("max_attempts", OUTBOX_MAX_ATTEMPTS))

# Separate, non-locking statement: the only one that reads the clock for a budget check.
CLOCK_SQL: Final = text(
    "SELECT clock_timestamp() AS db_now, e.lease_expires_at, "
    "r.expires_at <= clock_timestamp() AS registration_expired "
    "FROM email_outbox e JOIN pending_registrations r ON r.id = e.registration_id "
    "WHERE e.id = :event_id AND e.lease_token = :lease_token AND e.status = 'sending'"
)


@dataclass(frozen=True, slots=True)
class Claim:
    event_id: uuid.UUID
    registration_id: uuid.UUID
    lease_token: uuid.UUID
    attempts: int


# Deployment-wide send cap. Every claim may reach SMTP, so claims are what is counted: an
# event's ``attempts`` all happen between its creation and its ``finished_at``, so the events
# still active or finished within the window hold every attempt made in it (and possibly a few
# made earlier: the count errs on the side of sending less). Counting and claiming happen under
# one transaction-scoped advisory lock, so concurrent notifiers (the long-running one and a
# scheduled ``--once`` run) cannot both take the last slot.
DISPATCH_LOCK_KEY: Final = 0x56495131  # "VIQ1"; only the outbox claim uses it
_DISPATCH_LOCK_SQL: Final = text("SELECT pg_advisory_xact_lock(:key)")
RECENT_ATTEMPTS_SQL: Final = text(
    "SELECT COALESCE(SUM(attempts), 0) FROM email_outbox WHERE finished_at IS NULL "
    "OR finished_at > clock_timestamp() - make_interval(secs => :window_s)"
)


@dataclass(frozen=True, slots=True)
class DispatchCap:
    """At most ``limit`` claims (possible SMTP attempts) per rolling ``window_s`` seconds."""

    limit: int
    window_s: int


class DispatchCapReached:
    """Returned by :func:`claim_one` when the cap allows no further attempt now."""


CAP_REACHED: Final = DispatchCapReached()


def recent_attempts(session: Session, *, window_s: int) -> int:
    return int(session.scalar(RECENT_ATTEMPTS_SQL, {"window_s": window_s}) or 0)


def claim_one(
    session: Session, *, lease_s: float, cap: DispatchCap | None = None
) -> Claim | DispatchCapReached | None:
    """Claim the next due event (or reclaim one whose lease expired), or None. With ``cap``, the
    claim is refused (:data:`CAP_REACHED`) once the window's attempts reach the limit."""
    if cap is not None:
        session.execute(_DISPATCH_LOCK_SQL, {"key": DISPATCH_LOCK_KEY})
        if recent_attempts(session, window_s=cap.window_s) >= cap.limit:
            return CAP_REACHED
    row = session.execute(CLAIM_SQL, {"lease_s": lease_s}).one_or_none()
    if row is None:
        return None
    return Claim(row.id, row.registration_id, row.lease_token, row.attempts)


@dataclass(frozen=True, slots=True)
class LockedForSend:
    """State read under both row locks, with the timing of the separate clock read."""

    email: str
    registration_expired: bool
    db_now: datetime
    lease_expires_at: datetime
    m0: float
    m1: float
    wall_at_m1: float


def lock_rows(session: Session, claimed: Claim) -> str | None:
    """Lock the registration, then the event; the registration's address if the event is still
    ours (``sending`` with our lease), else None. Reads no clock."""
    email = session.scalar(
        select(PendingRegistration.email)
        .where(PendingRegistration.id == claimed.registration_id)
        .with_for_update()
    )
    event = session.execute(
        select(EmailOutbox.status, EmailOutbox.lease_token)
        .where(EmailOutbox.id == claimed.event_id)
        .with_for_update()
    ).one_or_none()
    if (
        event is None
        or event.status != OutboxStatus.SENDING.value
        or event.lease_token != claimed.lease_token
        or email is None
    ):
        return None
    return email


def lock_for_send(session: Session, claimed: Claim) -> LockedForSend | None:
    """Steps 1-5 of a budget check. None if the event is no longer ours (lease lost or
    cancelled); nothing is written either way.

    1. lock the registration; 2. lock the event and check the lease (:func:`lock_rows`);
    3. ``m0``; 4. read ``clock_timestamp()`` and ``lease_expires_at`` in a separate statement
    without ``FOR UPDATE``; 5. ``m1``. Lock waits all happen before ``m0``, so they can only make
    the computed deadline earlier.
    """
    email = lock_rows(session, claimed)
    if email is None:
        return None
    m0 = time.monotonic()
    clock = session.execute(
        CLOCK_SQL, {"event_id": claimed.event_id, "lease_token": claimed.lease_token}
    ).one_or_none()
    m1 = time.monotonic()
    wall_at_m1 = time.time()
    if clock is None:  # pragma: no cover - both rows are locked by this transaction
        return None
    return LockedForSend(
        email=email,
        registration_expired=bool(clock.registration_expired),
        db_now=clock.db_now,
        lease_expires_at=clock.lease_expires_at,
        m0=m0,
        m1=m1,
        wall_at_m1=wall_at_m1,
    )


def insert_token(
    session: Session, claimed: Claim, *, email: str, token_hash: bytes, reset: bool = False
) -> None:
    session.add(
        EmailVerificationToken(
            registration_id=claimed.registration_id,
            outbox_event_id=claimed.event_id,
            email=email,
            token_hash=token_hash,
            expires_at=func.now() + (timedelta(minutes=30) if reset else VERIFICATION_TOKEN_TTL),
        )
    )
    session.flush()


def _fenced(claimed: Claim) -> Update:
    return update(EmailOutbox).where(
        EmailOutbox.id == claimed.event_id,
        EmailOutbox.lease_token == claimed.lease_token,
        EmailOutbox.status == OutboxStatus.SENDING.value,
    )


def mark_sent(session: Session, claimed: Claim) -> bool:
    """Accepted by SMTP: finish the event and delete the tokens of the registration's other
    (necessarily older: only one event is active at a time) events — a safe replacement,
    since this newer email has been accepted. This event's own tokens (siblings) remain."""
    result = session.execute(
        _fenced(claimed).values(
            status=OutboxStatus.SENT.value,
            lease_token=None,
            lease_expires_at=None,
            last_error=None,
            sent_at=text("now()"),
            finished_at=text("now()"),
        )
    )
    if result.rowcount != 1:  # type: ignore[attr-defined]
        return False
    session.execute(
        delete(EmailVerificationToken).where(
            EmailVerificationToken.registration_id == claimed.registration_id,
            EmailVerificationToken.outbox_event_id != claimed.event_id,
        )
    )
    return True


def mark_failed(session: Session, claimed: Claim, error: OutboxError) -> bool:
    result = session.execute(
        _fenced(claimed).values(
            status=OutboxStatus.FAILED.value,
            lease_token=None,
            lease_expires_at=None,
            last_error=error.value,
            finished_at=text("now()"),
        )
    )
    return bool(result.rowcount == 1)  # type: ignore[attr-defined]


def release_for_retry(session: Session, claimed: Claim, error: OutboxError, delay_s: float) -> bool:
    """Back to ``pending``; not claimable again before ``delay_s`` (database clock)."""
    result = session.execute(
        _fenced(claimed).values(
            status=OutboxStatus.PENDING.value,
            lease_token=None,
            lease_expires_at=None,
            last_error=error.value,
            next_attempt_at=text("clock_timestamp() + make_interval(secs => :delay_s)").bindparams(
                delay_s=delay_s
            ),
        )
    )
    return bool(result.rowcount == 1)  # type: ignore[attr-defined]


def cancel(session: Session, claimed: Claim, error: OutboxError) -> bool:
    result = session.execute(
        _fenced(claimed).values(
            status=OutboxStatus.CANCELLED.value,
            lease_token=None,
            lease_expires_at=None,
            last_error=error.value,
            finished_at=text("now()"),
        )
    )
    return bool(result.rowcount == 1)  # type: ignore[attr-defined]


# ── Housekeeping ──────────────────────────────────────────────


def prune_expired_registrations(session: Session, *, batch: int) -> int:
    """Lock a batch of expired registrations (skipping any in use), cancel their active
    events, and delete them with their tokens. Events are kept, unlinked."""
    ids = list(
        session.scalars(
            select(PendingRegistration.id)
            .where(PendingRegistration.expires_at <= text("clock_timestamp()"))
            .order_by(PendingRegistration.expires_at)
            .limit(batch)
            .with_for_update(skip_locked=True)
        )
    )
    if not ids:
        return 0
    session.execute(
        update(EmailOutbox)
        .where(
            EmailOutbox.registration_id.in_(ids),
            EmailOutbox.status.in_([OutboxStatus.PENDING.value, OutboxStatus.SENDING.value]),
        )
        .values(
            status=OutboxStatus.CANCELLED.value,
            lease_token=None,
            lease_expires_at=None,
            last_error=OutboxError.INELIGIBLE.value,
            finished_at=text("now()"),
        )
    )
    session.execute(delete(PendingRegistration).where(PendingRegistration.id.in_(ids)))
    return len(ids)


def fail_exhausted_leases(session: Session) -> int:
    """Events whose last allowed attempt's lease expired can never be claimed again."""
    result = session.execute(
        update(EmailOutbox)
        .where(
            EmailOutbox.status == OutboxStatus.SENDING.value,
            EmailOutbox.lease_expires_at < text("clock_timestamp()"),
            EmailOutbox.attempts >= OUTBOX_MAX_ATTEMPTS,
        )
        .values(
            status=OutboxStatus.FAILED.value,
            lease_token=None,
            lease_expires_at=None,
            last_error=OutboxError.LEASE_EXPIRED.value,
            finished_at=text("now()"),
        )
    )
    return int(result.rowcount)  # type: ignore[attr-defined]


def prune_finished_events(session: Session, *, batch: int) -> int:
    ids = (
        select(EmailOutbox.id)
        .where(
            EmailOutbox.finished_at
            < text(f"now() - interval '{FINISHED_EVENT_RETENTION.days} days'")
        )
        .limit(batch)
    )
    result = session.execute(delete(EmailOutbox).where(EmailOutbox.id.in_(ids)))
    return int(result.rowcount)  # type: ignore[attr-defined]


# ── Health (security review F14) ──────────────────────────────


def backlog(session: Session) -> Backlog:
    """Counts for the health check, timed by the database clock. One pass over the outbox, which
    housekeeping keeps short (finished events are pruned)."""
    pending_due = (EmailOutbox.status == OutboxStatus.PENDING.value) & (
        EmailOutbox.next_attempt_at <= func.now()
    )
    row = session.execute(
        select(
            func.now(),
            func.count().filter(pending_due),
            func.min(EmailOutbox.next_attempt_at).filter(pending_due),
            func.count().filter(EmailOutbox.status == OutboxStatus.SENDING.value),
            func.count().filter(
                (EmailOutbox.status == OutboxStatus.FAILED.value)
                & (EmailOutbox.finished_at > func.now() - timedelta(hours=24))
            ),
        ).select_from(EmailOutbox)
    ).one()
    now, due, oldest_due, sending, failed = row
    return Backlog(
        due=due,
        oldest_due_age_s=None if oldest_due is None else (now - oldest_due).total_seconds(),
        sending=sending,
        failed_24h=failed,
    )
