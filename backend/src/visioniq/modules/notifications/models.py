"""The transactional email outbox (Phase 2.3, ADR-0010).

An ``email_outbox`` row is written in the same transaction as the change that requires an email,
so an email is never lost and never sent for a change that rolled back. The dispatcher
(:mod:`visioniq.modules.notifications.dispatcher`) claims due rows with ``FOR UPDATE SKIP LOCKED``
and a lease, sends outside any transaction, and records the result only while it still holds the
lease (``WHERE lease_token = :mine``).

- **No personal data:** rows hold no address, token or link: only a link to the registration
  (set to NULL when the registration is deleted), state, counters, timestamps and an error
  category. Finished rows are kept for 30 days, then pruned.
- ``pending`` and ``sending`` rows require a registration, so the database refuses to delete a
  registration whose email is still active: every deletion path must cancel the event first.
- At most one active (``pending``/``sending``) event per registration (partial unique index).
- ``attempts`` counts claims, including reclaims of expired leases, and never exceeds
  :data:`OUTBOX_MAX_ATTEMPTS`; the claim query, this CHECK and the migration use the same value.
"""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Final

from sqlalchemy import (
    DDL,
    CheckConstraint,
    ForeignKey,
    Index,
    SmallInteger,
    String,
    event,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from visioniq.db import notify as notify_sql
from visioniq.db.base import Base
from visioniq.db.columns import CreatedAt, UUIDPrimaryKey

OUTBOX_MAX_ATTEMPTS: Final = 6


class OutboxKind(StrEnum):
    VERIFY_REGISTRATION = "verify_registration"


class OutboxStatus(StrEnum):
    PENDING = "pending"
    SENDING = "sending"
    SENT = "sent"
    FAILED = "failed"
    CANCELLED = "cancelled"


class OutboxError(StrEnum):
    """``last_error`` categories. Never a message: provider replies can quote the address."""

    TEMPORARY = "temporary"
    PERMANENT = "permanent"
    UNKNOWN = "unknown"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    INELIGIBLE = "ineligible"
    LEASE_EXPIRED = "lease_expired"
    INSUFFICIENT_BUDGET = "insufficient_budget"


ACTIVE_STATUSES: Final = (OutboxStatus.PENDING, OutboxStatus.SENDING)
TERMINAL_STATUSES: Final = (OutboxStatus.SENT, OutboxStatus.FAILED, OutboxStatus.CANCELLED)


def _sql_list(values: tuple[StrEnum, ...] | type[StrEnum]) -> str:
    return ", ".join(f"'{value.value}'" for value in values)


_ACTIVE = f"status IN ({_sql_list(ACTIVE_STATUSES)})"
_TERMINAL = f"status IN ({_sql_list(TERMINAL_STATUSES)})"


class EmailOutbox(Base):
    __tablename__ = "email_outbox"
    __table_args__ = (
        CheckConstraint(f"kind IN ({_sql_list(OutboxKind)})", name="kind_valid"),
        CheckConstraint(f"status IN ({_sql_list(OutboxStatus)})", name="status_valid"),
        CheckConstraint(
            f"last_error IS NULL OR last_error IN ({_sql_list(OutboxError)})",
            name="last_error_valid",
        ),
        CheckConstraint(
            f"attempts BETWEEN 0 AND {OUTBOX_MAX_ATTEMPTS}", name="attempts_within_limit"
        ),
        # Both lease columns are set exactly while the event is being sent.
        CheckConstraint(
            "(lease_token IS NULL) = (lease_expires_at IS NULL) "
            "AND (status = 'sending') = (lease_token IS NOT NULL)",
            name="lease_iff_sending",
        ),
        CheckConstraint(
            f"NOT ({_ACTIVE}) OR registration_id IS NOT NULL", name="active_has_registration"
        ),
        CheckConstraint(f"({_TERMINAL}) = (finished_at IS NOT NULL)", name="finished_iff_terminal"),
        CheckConstraint("(status = 'sent') = (sent_at IS NOT NULL)", name="sent_iff_sent_at"),
        Index(
            "uq_email_outbox_active_registration",
            "registration_id",
            unique=True,
            postgresql_where=text(_ACTIVE),
        ),
        Index(
            "ix_email_outbox_pending_due",
            "next_attempt_at",
            postgresql_where=text("status = 'pending'"),
        ),
        Index(
            "ix_email_outbox_sending_lease",
            "lease_expires_at",
            postgresql_where=text("status = 'sending'"),
        ),
        Index(
            "ix_email_outbox_finished_at",
            "finished_at",
            postgresql_where=text("finished_at IS NOT NULL"),
        ),
    )

    id: Mapped[UUIDPrimaryKey]
    kind: Mapped[str] = mapped_column(String(32))
    registration_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("pending_registrations.id", ondelete="SET NULL"), index=True
    )
    status: Mapped[str] = mapped_column(String(16), server_default=OutboxStatus.PENDING.value)
    attempts: Mapped[int] = mapped_column(SmallInteger(), server_default="0")
    next_attempt_at: Mapped[datetime] = mapped_column(server_default=func.now())
    lease_token: Mapped[uuid.UUID | None]
    lease_expires_at: Mapped[datetime | None]
    last_error: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[CreatedAt]
    sent_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


# The notifier's NOTIFY trigger (migration f3a1c9d2b7e4), also for schemas built from these models.
event.listen(EmailOutbox.__table__, "after_create", DDL(notify_sql.OUTBOX_FUNCTION_SQL))  # type: ignore[no-untyped-call]
event.listen(EmailOutbox.__table__, "after_create", DDL(notify_sql.OUTBOX_TRIGGER_SQL))  # type: ignore[no-untyped-call]
