"""Outcome of one send attempt, shared by the senders, the supervisor and the dispatcher."""

from dataclasses import dataclass
from enum import StrEnum

from visioniq.modules.notifications.models import OutboxError


class SendOutcome(StrEnum):
    SENT = "sent"  # the server accepted the message
    PERMANENT = "permanent"  # the server refused it permanently (5xx)
    TEMPORARY = "temporary"  # not accepted: the end-of-data marker was never sent, or a 4xx
    UNKNOWN = "unknown"  # the marker was sent but no final reply was seen: it may be accepted


@dataclass(frozen=True, slots=True)
class SendResult:
    outcome: SendOutcome
    error: OutboxError | None = None
    stage: str | None = None  # last progress stage (SMTP); never contains data
    exit_status: int | None = None
