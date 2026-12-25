"""Session retention (docs/privacy.md; security review F2).

Session rows hold the client's IP address and user agent. They are kept for 30 days after the
session stops being usable, then deleted:

- an **expired** session 30 days after its absolute expiry (``expires_at``);
- a **revoked** session (logout, password change, a newer login in the same browser) 30 days
  after ``revoked_at``;
- whichever comes first. A session that is neither expired nor revoked never matches.

A session that ended by inactivity (idle timeout) keeps its absolute ``expires_at``, so it is
deleted 30 days after that, never earlier than the documented retention.

Runs in the notifier's hourly housekeeping (synchronous SQLAlchemy, like the rest of that
process), in bounded batches. Each batch locks its rows with ``FOR UPDATE SKIP LOCKED``, so
concurrent housekeeping runs (several notifiers) never wait on each other or delete a row twice.
Only counts are logged: never session IDs, IP addresses or user agents.
"""

from datetime import timedelta
from typing import Final

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from visioniq.modules.identity.models import UserSession

SESSION_RETENTION: Final = timedelta(days=30)


def prune_sessions(session: Session, *, batch: int) -> int:
    """Delete at most ``batch`` sessions that expired, or were revoked, more than
    :data:`SESSION_RETENTION` ago (database clock). Returns how many were deleted."""
    if batch < 1:
        raise ValueError("batch must be at least 1")
    cutoff = func.now() - SESSION_RETENTION
    ids = list(
        session.scalars(
            select(UserSession.id)
            .where(
                or_(
                    UserSession.expires_at < cutoff,
                    # NULL (never revoked) compares as unknown, so it never matches.
                    UserSession.revoked_at < cutoff,
                )
            )
            .order_by(UserSession.expires_at)
            .limit(batch)
            .with_for_update(skip_locked=True)
        )
    )
    if not ids:
        return 0
    session.execute(delete(UserSession).where(UserSession.id.in_(ids)))
    return len(ids)
