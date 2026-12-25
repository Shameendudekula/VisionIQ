"""The test-run clock plugin (tests/support/run_clock.py; security review F12 and F13)."""

import pytest

from tests.conftest import BACKEND_ROOT
from tests.support.run_clock import SUSPEND_THRESHOLD_S, ClockReading

INNER_TESTS = """
import time

_real_time = time.time


def test_spans_a_suspend():
    # As after laptop sleep: the wall clock has moved on, the monotonic clock has not.
    time.time = lambda: _real_time() + 10.0
    assert False, "a timing assertion that failed"


def test_after_the_suspend():
    assert True
"""


def test_unaccounted_time_is_wall_time_without_monotonic_time() -> None:
    start = ClockReading(wall_s=1000.0, monotonic_s=50.0)
    assert ClockReading(wall_s=1005.0, monotonic_s=55.0).unaccounted_since(start) == 0
    assert ClockReading(wall_s=1065.0, monotonic_s=55.0).unaccounted_since(start) == 60
    assert ClockReading(wall_s=1000.0, monotonic_s=50.0).iso == "1970-01-01T00:16:40+00:00"
    assert SUSPEND_THRESHOLD_S == 2.0


def test_a_suspend_is_reported_with_the_failure_and_in_the_summary(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", str(BACKEND_ROOT))
    pytester.makepyfile(test_inner=INNER_TESTS)

    result = pytester.runpytest_subprocess(
        "-p", "tests.support.run_clock", "-p", "no:cacheprovider", "-q"
    )

    result.assert_outcomes(failed=1, passed=1)
    output = result.stdout.str()
    # The failure carries the explanation...
    assert "host clock" in output
    assert "ran 10.0 s ahead of the monotonic clock during this test" in output
    # ...and the summary names the run's times and the affected test (only that one).
    result.stdout.fnmatch_lines(
        [
            "*run clock*",
            "started *, ended * (UTC); wall clock * s, monotonic * s",
            "host clock gap of 10.0 s during test_inner.py::test_spans_a_suspend",
        ]
    )
    assert "test_after_the_suspend" not in output.split("run clock", 1)[1]
