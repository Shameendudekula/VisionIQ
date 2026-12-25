"""Converting a database lease into a local send deadline (ADR-0010 §6.1).

The dispatcher's lease expiry lives on the database clock; the SMTP child is bounded by local
monotonic and wall clocks. :func:`compute_send_deadline` converts one into the other
conservatively:

- the caller holds every row lock *before* recording ``m0``, then reads ``clock_timestamp()`` and
  ``lease_expires_at`` in a separate, non-locking statement, then records ``m1``;
- ``R = lease_expires_at - db_now`` is measured entirely on the database clock;
- the database read its clock at some local moment between ``m0`` and ``m1``, so the lease
  expires no earlier than ``m0 + R`` in local monotonic time. Using ``m0`` means query latency
  can only make the deadline earlier, never later;
- ``D = min(m1 + send_budget, m0 + R - margin)``; a send starts only if ``D - m1`` is at least the
  minimum budget.

The resulting :class:`SendDeadline` is immutable and is passed unchanged to the SMTP child.
"""

import math
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Final


@dataclass(frozen=True, slots=True)
class DispatchTiming:
    """Approved dispatcher settings (P8). Tests pass shorter values; production uses defaults."""

    lease_s: float = 120.0
    margin_s: float = 30.0
    send_budget_s: float = 60.0
    minimum_budget_s: float = 10.0
    kill_grace_s: float = 2.0
    poll_interval_s: float = 5.0

    def __post_init__(self) -> None:
        values = (self.lease_s, self.margin_s, self.send_budget_s, self.minimum_budget_s)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("dispatch timings must be positive")
        # A claim processed promptly always gets the full send budget, so an insufficient
        # budget can only come from an unusual delay after the claim, never from configuration.
        if self.lease_s - self.margin_s < self.send_budget_s + self.minimum_budget_s:
            raise ValueError("lease - margin must be at least send budget + minimum budget")
        if self.kill_grace_s <= 0 or self.poll_interval_s <= 0:
            raise ValueError("invalid dispatcher setting")


DEFAULT_TIMING: Final = DispatchTiming()


@dataclass(frozen=True, slots=True)
class SendDeadline:
    """The validated lease and the deadline derived from it (check B), exactly as given to the
    SMTP child. ``monotonic_s``/``wall_s`` are the absolute deadline D."""

    event_id: uuid.UUID
    lease_token: uuid.UUID
    lease_expires_at: datetime
    db_now: datetime
    m0: float
    m1: float
    monotonic_s: float
    wall_s: float

    @property
    def budget_s(self) -> float:
        return self.monotonic_s - self.m1

    def child_argv(self) -> tuple[str, str]:
        """The child's deadline arguments; ``repr`` round-trips floats exactly."""
        return repr(self.monotonic_s), repr(self.wall_s)


def compute_send_deadline(
    *,
    event_id: uuid.UUID,
    lease_token: uuid.UUID,
    lease_expires_at: datetime,
    db_now: datetime,
    m0: float,
    m1: float,
    wall_at_m1: float,
    timing: DispatchTiming,
) -> SendDeadline:
    if m1 < m0:
        raise ValueError("m1 must not precede m0")
    remaining_lease_s = (lease_expires_at - db_now).total_seconds()
    deadline_mono = min(m1 + timing.send_budget_s, m0 + remaining_lease_s - timing.margin_s)
    return SendDeadline(
        event_id=event_id,
        lease_token=lease_token,
        lease_expires_at=lease_expires_at,
        db_now=db_now,
        m0=m0,
        m1=m1,
        monotonic_s=deadline_mono,
        wall_s=wall_at_m1 + (deadline_mono - m1),
    )


def has_sufficient_budget(deadline: SendDeadline, timing: DispatchTiming) -> bool:
    return deadline.budget_s >= timing.minimum_budget_s
