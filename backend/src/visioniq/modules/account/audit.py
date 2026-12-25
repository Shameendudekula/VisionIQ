"""Write only non-sensitive metadata in the transaction being audited."""

import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from visioniq.modules.account.models import AuditEvent


def record(
    db: AsyncSession, event: str, uid: uuid.UUID | None, *, count: int | None = None
) -> None:
    db.add(AuditEvent(user_id=uid, event=event, details={} if count is None else {"count": count}))
