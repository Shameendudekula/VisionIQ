"""Test-only launcher that injects one fault, then runs the production SMTP child unchanged.

Started like the real child: ``python -I -S smtp_child_faults.py <fault[:arg]> <D_mono> <D_wall>``.
Standard library only (``-I`` puts nothing from the project on ``sys.path``). The production
script contains no test hooks: faults patch standard-library functions before ``runpy`` runs it,
or ``exec`` it with inherited signal state.

Faults:
- ``inherit_ignored_blocked_alarm``: set ``SIGALRM`` to ``SIG_IGN`` and block it, then ``exec``
  the real child (both are inherited across ``exec``).
- ``setitimer_fails`` / ``getitimer_not_armed`` / ``sigmask_fails``: break one arming step.
- ``network_before_arming:<port>``: try to connect to ``<port>`` just before the timer is armed.
- ``dns_hangs`` / ``connect_hangs``: block forever inside ``getaddrinfo`` / ``connect`` (an
  audit hook that sleeps), so only the kernel timer can end the child.
- ``hang_after_arming``: block ``SIGALRM`` after arming and sleep, neutralising the child's own
  timer, so only the parent's backstop can end it.
- ``slow_terminator_progress``: delay the ``terminator_started`` progress write by 0.5 s, so the
  test can close the progress pipe just before it.
"""

import os
import runpy
import signal
import sys
import time

CHILD = os.path.join(  # noqa: PTH118 - pathlib is avoided to keep imports minimal
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),  # noqa: PTH100, PTH120
    "src",
    "visioniq",
    "modules",
    "notifications",
    "smtp_child.py",
)


def _sleep_forever() -> None:
    while True:
        time.sleep(3600)


def main() -> None:
    fault, _, arg = sys.argv[1].partition(":")
    deadline_args = sys.argv[2:]

    if fault == "inherit_ignored_blocked_alarm":
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        os.execv(sys.executable, [sys.executable, "-I", "-S", CHILD, *deadline_args])  # noqa: S606

    if fault == "setitimer_fails":

        def broken_setitimer(*_: object) -> object:
            raise OSError("injected setitimer failure")

        signal.setitimer = broken_setitimer  # type: ignore[assignment]
    elif fault == "getitimer_not_armed":
        signal.getitimer = lambda _which: (0.0, 0.0)
    elif fault == "sigmask_fails":

        def broken_sigmask(*_: object) -> object:
            raise OSError("injected pthread_sigmask failure")

        signal.pthread_sigmask = broken_sigmask  # type: ignore[assignment]
    elif fault == "network_before_arming":
        real_setitimer = signal.setitimer

        def connect_first(*args: object) -> object:
            import socket

            socket.create_connection(("127.0.0.1", int(arg)), timeout=1)
            return real_setitimer(*args)  # type: ignore[arg-type]

        signal.setitimer = connect_first  # type: ignore[assignment]
    elif fault in ("dns_hangs", "connect_hangs"):
        event = "socket.getaddrinfo" if fault == "dns_hangs" else "socket.connect"

        def hang(name: str, _args: tuple[object, ...]) -> None:
            if name == event:
                _sleep_forever()

        sys.addaudithook(hang)
    elif fault == "hang_after_arming":
        real_read = os.read

        def read_then_hang(fd: int, n: int) -> bytes:
            if fd == 0:
                signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
                _sleep_forever()
            return real_read(fd, n)

        os.read = read_then_hang
    elif fault == "slow_terminator_progress":
        real_write = os.write

        def slow_write(fd: int, data: object) -> int:
            if fd == 1 and b'"terminator_started"' in bytes(data):  # type: ignore[call-overload]
                time.sleep(0.5)
            return real_write(fd, data)  # type: ignore[arg-type]

        os.write = slow_write
    else:
        raise SystemExit(f"unknown fault {fault!r}")

    sys.argv = [CHILD, *deadline_args]
    runpy.run_path(CHILD, run_name="__main__")


if __name__ == "__main__":
    main()
