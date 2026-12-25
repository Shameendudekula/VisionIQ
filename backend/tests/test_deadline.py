"""Deadline conversion (C1) and the approved timing relationships (R5)."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from visioniq.modules.notifications.deadline import (
    DEFAULT_TIMING,
    DispatchTiming,
    compute_send_deadline,
    has_sufficient_budget,
)

DB_NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


def convert(
    *, remaining_lease_s: float, m0: float, m1: float, timing: DispatchTiming = DEFAULT_TIMING
) -> float:
    deadline = compute_send_deadline(
        event_id=uuid.uuid4(),
        lease_token=uuid.uuid4(),
        lease_expires_at=DB_NOW + timedelta(seconds=remaining_lease_s),
        db_now=DB_NOW,
        m0=m0,
        m1=m1,
        wall_at_m1=1_000_000.0,
        timing=timing,
    )
    return deadline.monotonic_s


def test_approved_defaults() -> None:
    assert (DEFAULT_TIMING.lease_s, DEFAULT_TIMING.margin_s) == (120.0, 30.0)
    assert (DEFAULT_TIMING.send_budget_s, DEFAULT_TIMING.minimum_budget_s) == (60.0, 10.0)
    assert (DEFAULT_TIMING.kill_grace_s, DEFAULT_TIMING.poll_interval_s) == (2.0, 5.0)
    # One event per claim is structural (the claim query takes LIMIT 1), not a setting.
    assert not hasattr(DEFAULT_TIMING, "claim_batch")


def test_r5_lease_minus_margin_covers_the_full_budget() -> None:
    t = DEFAULT_TIMING
    assert t.lease_s - t.margin_s >= t.send_budget_s + t.minimum_budget_s
    # A claim processed at once (the whole lease remaining) gets the full send budget.
    assert convert(remaining_lease_s=t.lease_s, m0=100.0, m1=100.0) == 100.0 + t.send_budget_s


def test_r5_inconsistent_timings_are_refused() -> None:
    with pytest.raises(ValueError, match="lease - margin"):
        DispatchTiming(lease_s=60, margin_s=30, send_budget_s=60, minimum_budget_s=10)
    with pytest.raises(ValueError, match="positive"):
        DispatchTiming(margin_s=0)


def test_c1_the_lease_bound_uses_m0_not_m1() -> None:
    # 20 s of lease left at the database; the clock read took 5 s locally (m0=100, m1=105).
    deadline = convert(remaining_lease_s=20 + DEFAULT_TIMING.margin_s, m0=100.0, m1=105.0)
    assert deadline == 100.0 + 20.0  # m0 + R - margin, not m1 + R - margin


def test_c1_query_latency_only_makes_the_deadline_earlier() -> None:
    remaining = 50 + DEFAULT_TIMING.margin_s
    fast = convert(remaining_lease_s=remaining, m0=100.0, m1=100.01)
    slow = convert(remaining_lease_s=remaining, m0=100.0, m1=103.0)
    assert slow <= fast
    # Never later than the earliest possible local lease expiry minus the margin.
    assert slow <= 100.0 + remaining - DEFAULT_TIMING.margin_s


def test_c1_the_send_budget_caps_the_deadline() -> None:
    assert convert(remaining_lease_s=1000.0, m0=100.0, m1=100.5) == 100.5 + 60.0


def test_c1_the_minimum_budget_is_enforced() -> None:
    timing = DEFAULT_TIMING
    enough = compute_send_deadline(
        event_id=uuid.uuid4(),
        lease_token=uuid.uuid4(),
        lease_expires_at=DB_NOW + timedelta(seconds=timing.margin_s + 10),
        db_now=DB_NOW,
        m0=100.0,
        m1=100.0,
        wall_at_m1=0.0,
        timing=timing,
    )
    short = compute_send_deadline(
        event_id=uuid.uuid4(),
        lease_token=uuid.uuid4(),
        lease_expires_at=DB_NOW + timedelta(seconds=timing.margin_s + 9.99),
        db_now=DB_NOW,
        m0=100.0,
        m1=100.0,
        wall_at_m1=0.0,
        timing=timing,
    )
    assert has_sufficient_budget(enough, timing)
    assert not has_sufficient_budget(short, timing)


def test_c1_the_wall_clock_copy_matches_the_monotonic_deadline() -> None:
    deadline = compute_send_deadline(
        event_id=uuid.uuid4(),
        lease_token=uuid.uuid4(),
        lease_expires_at=DB_NOW + timedelta(seconds=200),
        db_now=DB_NOW,
        m0=100.0,
        m1=101.0,
        wall_at_m1=5000.0,
        timing=DEFAULT_TIMING,
    )
    assert deadline.wall_s - 5000.0 == pytest.approx(deadline.monotonic_s - 101.0)
    assert deadline.budget_s == pytest.approx(60.0)


def test_m1_before_m0_is_refused() -> None:
    with pytest.raises(ValueError, match="m1"):
        convert(remaining_lease_s=100, m0=10.0, m1=9.0)
