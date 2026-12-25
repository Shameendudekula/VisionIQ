"""Producer side of the email outbox: statements run inside the API's own transactions.

Callers hold the registration's row lock (``FOR UPDATE``) for the whole transaction, which
serialises every producer for one registration; the dispatcher takes the same lock, registration
first, whenever it touches the registration's events, so producers and the dispatcher never
deadlock and never interleave on one registration.

Merging (P7): a request is merged, changing nothing, while the registration has an active
(pending or sending) event or its latest email was accepted less than :data:`RESEND_COOLDOWN`
ago. Tokens are never created or deleted here: the dispatcher creates one per send, and older
tokens are deleted only when a newer email has been accepted (ADR-0010).
"""

import uuid
from datetime import timedelta
from enum import StrEnum
from typing import Final

from sqlalchemy import Update, exists, func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from visioniq.modules.notifications.models import (
    ACTIVE_STATUSES,
    EmailOutbox,
    OutboxKind,
    OutboxStatus,
)

RESEND_COOLDOWN: Final = timedelta(minutes=2)


class EmailRequestResult(StrEnum):
    QUEUED = "queued"
    MERGED = "merged"


def cancel_active_events(registration_id: uuid.UUID) -> Update:
    """Cancel the registration's active event (if any) so the registration can be deleted.
    A dispatcher still sending it loses its lease: its finish write then matches nothing."""
    return (
        update(EmailOutbox)
        .where(
            EmailOutbox.registration_id == registration_id,
            EmailOutbox.status.in_(ACTIVE_STATUSES),
        )
        .values(
            status=OutboxStatus.CANCELLED.value,
            lease_token=None,
            lease_expires_at=None,
            finished_at=func.now(),
        )
    )


async def queue_verification_email(
    session: AsyncSession, registration_id: uuid.UUID
) -> EmailRequestResult:
    """Queue a verification email unless the request merges. The caller holds the
    registration's row lock and owns the transaction."""
    active = exists().where(
        EmailOutbox.registration_id == registration_id,
        EmailOutbox.status.in_(ACTIVE_STATUSES),
    )
    recently_sent = exists().where(
        EmailOutbox.registration_id == registration_id,
        EmailOutbox.status == OutboxStatus.SENT.value,
        EmailOutbox.sent_at > func.now() - RESEND_COOLDOWN,
    )
    if await session.scalar(select(active | recently_sent)):
        return EmailRequestResult.MERGED
    await session.execute(
        insert(EmailOutbox).values(
            kind=OutboxKind.VERIFY_REGISTRATION.value, registration_id=registration_id
        )
    )
    return EmailRequestResult.QUEUED
