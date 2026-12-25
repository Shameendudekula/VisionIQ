"""Parent-side supervision of the SMTP child (ADR-0010 §6; enforcement layer L4).

:func:`run_smtp_child` starts ``python -I -S smtp_child.py <D_mono> <D_wall>`` with

- ``close_fds=True``: the child inherits only stdin, stdout and stderr (never the parent's
  database or Redis sockets);
- a minimal environment (no ``PYTHON*`` variables; ``-I`` ignores them anyway);
- its own session, so terminal signals aimed at the notifier do not interrupt a send;
- the deadline exactly as validated by check B (:class:`SendDeadline`), and the payload
  (settings, credentials, message) on stdin only: never in argv or the environment.

It then reads progress lines until EOF or ``D + kill_grace``, kills the child if it is still
running then (a backstop for the child's own kernel timer), and **always reaps it**, also when
the parent itself fails. The parent being paused changes nothing for the child, whose deadline
does not depend on the parent.
"""

import json
import os
import selectors
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from visioniq.core.logging import get_logger
from visioniq.modules.notifications.deadline import SendDeadline
from visioniq.modules.notifications.models import OutboxError
from visioniq.modules.notifications.results import SendOutcome, SendResult
from visioniq.modules.notifications.smtp_child import (
    EXIT_DEADLINE_PASSED,
    EXIT_DEADLINE_UNAVAILABLE,
    EXIT_PAYLOAD_INVALID,
    MAX_PAYLOAD_BYTES,
)

logger = get_logger(__name__)

SMTP_CHILD_PATH: Final = Path(__file__).with_name("smtp_child.py")
SMTP_CHILD_COMMAND: Final = (sys.executable, "-I", "-S", str(SMTP_CHILD_PATH))
_MAX_PROGRESS_BYTES: Final = 64 * 1024

__all__ = [
    "MAX_PAYLOAD_BYTES",
    "SMTP_CHILD_COMMAND",
    "SMTP_CHILD_PATH",
    "ChildReport",
    "classify",
    "run_smtp_child",
]


@dataclass(frozen=True, slots=True)
class ChildReport:
    events: list[dict[str, Any]] = field(default_factory=list)
    exit_status: int | None = None  # negative: killed by that signal
    killed_by_parent: bool = False
    duration_s: float = 0.0

    def stages(self) -> list[str]:
        return [str(event.get("stage")) for event in self.events]

    def last(self, stage: str) -> dict[str, Any] | None:
        found: dict[str, Any] | None = None
        for event in self.events:
            if event.get("stage") == stage:
                found = event
        return found


def _parse_lines(buffer: bytes) -> tuple[list[dict[str, Any]], bytes]:
    events: list[dict[str, Any]] = []
    *lines, rest = buffer.split(b"\n")
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue  # not ours; never trusted beyond being ignored
        if isinstance(event, dict) and isinstance(event.get("stage"), str):
            events.append(event)
    return events, rest


def run_smtp_child(
    payload: bytes,
    deadline: SendDeadline,
    *,
    kill_grace_s: float,
    command: Sequence[str] = SMTP_CHILD_COMMAND,
    env: Mapping[str, str] | None = None,
    on_started: Callable[[int], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> ChildReport:
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("payload exceeds the child's limit")
    argv = [*command, *deadline.child_argv()]
    started = clock()
    process = subprocess.Popen(  # noqa: S603 - fixed interpreter and script; no shell
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        env=dict(env or {}),
        start_new_session=True,
    )
    killed = False
    events: list[dict[str, Any]] = []
    try:
        if on_started is not None:
            on_started(process.pid)
        if process.stdin is None or process.stdout is None:  # pragma: no cover - PIPEs above
            raise RuntimeError("child pipes missing")
        try:
            # At most 8 KiB, below every platform's pipe buffer: this write cannot block.
            process.stdin.write(payload)
            process.stdin.close()
        except BrokenPipeError:
            pass  # the child already exited (e.g. deadline passed); its status says why
        backstop = deadline.monotonic_s + kill_grace_s
        events = _read_progress(process.stdout.fileno(), until=backstop, clock=clock)
        try:
            process.wait(timeout=max(0.0, backstop - clock()))
        except subprocess.TimeoutExpired:
            process.kill()
            killed = True
            logger.warning("smtp_child_killed_by_parent", pid=process.pid)
    finally:
        if process.poll() is None:  # the parent failed or was interrupted: never leave it running
            process.kill()
        process.wait()  # always reap
        for stream in (process.stdin, process.stdout):
            if stream is not None and not stream.closed:
                stream.close()
    report = ChildReport(
        events=events,
        exit_status=process.returncode,
        killed_by_parent=killed,
        duration_s=clock() - started,
    )
    logger.info(
        "smtp_child_reaped",
        exit_status=report.exit_status,
        killed_by_parent=killed,
        last_stage=report.stages()[-1] if events else None,
        duration_ms=round(report.duration_s * 1000),
    )
    return report


def _read_progress(fd: int, *, until: float, clock: Callable[[], float]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    buffer = b""
    total = 0
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while True:
            remaining = until - clock()
            if remaining <= 0:
                break
            if not selector.select(timeout=remaining):
                continue
            chunk = os.read(fd, 4096)
            if not chunk:
                break  # EOF: the child exited (or closed stdout)
            total += len(chunk)
            if total > _MAX_PROGRESS_BYTES:
                break  # misbehaving child: stop reading; the backstop and reaping still apply
            parsed, buffer = _parse_lines(buffer + chunk)
            events.extend(parsed)
    return events


def classify(report: ChildReport) -> SendResult:
    """The outcome, from what the child confirmed through the pipe:

    - a final reply after the end-of-data marker: 2xx sent, 5xx permanent, 4xx temporary,
      anything else unknown;
    - ``terminator_started`` without a final reply: **unknown** (the server may have accepted
      the message, or may still accept it);
    - otherwise the marker was never sent, so the server cannot have accepted the message:
      permanent for a 5xx refusal, temporary for everything else.
    """
    last_stage = report.stages()[-1] if report.events else None
    final = report.last("final_reply")
    if final is not None:
        code = final.get("code")
        code = code if isinstance(code, int) else 0
        if 200 <= code < 300:
            return SendResult(SendOutcome.SENT, None, last_stage, report.exit_status)
        if 500 <= code < 600:
            return SendResult(
                SendOutcome.PERMANENT, OutboxError.PERMANENT, last_stage, report.exit_status
            )
        if 400 <= code < 500:
            return SendResult(
                SendOutcome.TEMPORARY, OutboxError.TEMPORARY, last_stage, report.exit_status
            )
        return SendResult(SendOutcome.UNKNOWN, OutboxError.UNKNOWN, last_stage, report.exit_status)
    if report.last("terminator_started") is not None:
        logger.warning("smtp_outcome_unknown", exit_status=report.exit_status)
        return SendResult(SendOutcome.UNKNOWN, OutboxError.UNKNOWN, last_stage, report.exit_status)
    rejected = report.last("rejected")
    if rejected is not None and isinstance(rejected.get("code"), int):
        if 500 <= rejected["code"] < 600:
            return SendResult(
                SendOutcome.PERMANENT, OutboxError.PERMANENT, last_stage, report.exit_status
            )
        return SendResult(
            SendOutcome.TEMPORARY, OutboxError.TEMPORARY, last_stage, report.exit_status
        )
    return SendResult(
        SendOutcome.TEMPORARY, _temporary_category(report), last_stage, report.exit_status
    )


def _temporary_category(report: ChildReport) -> OutboxError:
    error = report.last("error")
    kind = error.get("kind") if error else None
    if (
        report.killed_by_parent
        or report.exit_status == -signal.SIGALRM
        or report.exit_status == EXIT_DEADLINE_PASSED
        or kind == "deadline"
    ):
        logger.warning("smtp_deadline_reached", exit_status=report.exit_status)
        return OutboxError.TIMEOUT
    if kind in ("connection", "dns", "tls"):
        return OutboxError.CONNECTION
    if report.exit_status in (EXIT_DEADLINE_UNAVAILABLE, EXIT_PAYLOAD_INVALID):
        logger.error("smtp_child_setup_failed", exit_status=report.exit_status)
    return OutboxError.TEMPORARY
