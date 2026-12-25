"""Timestamps for test runs, and host-suspend detection (security review F12 and F13).

Several tests measure time: SMTP deadlines, lease budgets, lock waits, the 300 ms response floor.
``time.monotonic()`` stops while the machine is suspended (laptop sleep, on macOS and Linux),
but the wall clock does not, so a test that spans a suspend can fail without any fault in the
code. This plugin makes that visible instead of mysterious:

- the terminal summary shows when the run started and ended (UTC) and how long it took by each
  clock;
- a test during which the wall clock ran ahead of the monotonic clock by more than
  :data:`SUSPEND_THRESHOLD_S` gets a "host clock" section in its report (printed with its
  failure, if it failed) and is listed in the summary.

A gap can also come from the wall clock being stepped (e.g. by NTP), so the report says "suspended
or the wall clock was adjusted"; it never hides or retries a failure.
"""

import time
from collections.abc import Generator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

import pytest

SUSPEND_THRESHOLD_S: Final = 2.0


@dataclass(frozen=True, slots=True)
class ClockReading:
    wall_s: float
    monotonic_s: float

    @classmethod
    def now(cls) -> "ClockReading":
        return cls(time.time(), time.monotonic())

    def unaccounted_since(self, start: "ClockReading") -> float:
        """Wall-clock time that passed without monotonic time passing: suspend (or a step)."""
        return (self.wall_s - start.wall_s) - (self.monotonic_s - start.monotonic_s)

    @property
    def iso(self) -> str:
        return datetime.fromtimestamp(self.wall_s, UTC).isoformat(timespec="seconds")


_RUN_START: Final = pytest.StashKey[ClockReading]()
_SUSPENDED: Final = pytest.StashKey[list[tuple[str, float]]]()
_TEST_START: Final = pytest.StashKey[ClockReading]()


def _note(gap_s: float) -> str:
    return (
        f"the wall clock ran {gap_s:.1f} s ahead of the monotonic clock during this test: the "
        "host was suspended (e.g. laptop sleep) or its wall clock was adjusted. Timing "
        "assertions in this test may have failed for that reason alone."
    )


def pytest_sessionstart(session: pytest.Session) -> None:
    session.config.stash[_RUN_START] = ClockReading.now()
    session.config.stash[_SUSPENDED] = []


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(
    item: pytest.Item, nextitem: pytest.Item | None
) -> Generator[None, object, object]:
    start = ClockReading.now()
    item.stash[_TEST_START] = start
    result = yield
    gap_s = ClockReading.now().unaccounted_since(start)
    if gap_s > SUSPEND_THRESHOLD_S:
        item.config.stash[_SUSPENDED].append((item.nodeid, gap_s))
    return result


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report: pytest.TestReport = yield
    start = item.stash.get(_TEST_START, None)
    if start is not None:
        gap_s = ClockReading.now().unaccounted_since(start)
        if gap_s > SUSPEND_THRESHOLD_S:
            report.sections.append(("host clock", _note(gap_s)))
    return report


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, config: pytest.Config
) -> None:
    start = config.stash.get(_RUN_START, None)
    if start is None:
        return
    end = ClockReading.now()
    terminalreporter.write_sep("-", "run clock")
    terminalreporter.write_line(
        f"started {start.iso}, ended {end.iso} (UTC); "
        f"wall clock {end.wall_s - start.wall_s:.1f} s, "
        f"monotonic {end.monotonic_s - start.monotonic_s:.1f} s"
    )
    suspended = config.stash[_SUSPENDED]
    for nodeid, gap_s in suspended:
        terminalreporter.write_line(f"host clock gap of {gap_s:.1f} s during {nodeid}")
    total_gap_s = end.unaccounted_since(start)
    if not suspended and total_gap_s > SUSPEND_THRESHOLD_S:
        terminalreporter.write_line(
            f"host clock gap of {total_gap_s:.1f} s between tests (no test was affected)"
        )
