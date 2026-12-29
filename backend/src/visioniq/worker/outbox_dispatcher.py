"""The notifier process: sends outbox emails (ADR-0010). Separate from the Celery ML worker.

Run with ``python -m visioniq.worker.outbox_dispatcher``. Several notifiers may run at once: claims
use ``FOR UPDATE SKIP LOCKED`` and leases, so no event is processed by two of them at a time.

Health (security review F14, :mod:`visioniq.modules.notifications.health`): the running notifier
records a heartbeat after every pass of its loop (``VISIONIQ_NOTIFIER_HEARTBEAT_FILE``) and logs
backlog alerts. ``--check`` (a separate process, used by health checks) reads the heartbeat,
queries the outbox backlog, prints one JSON status line and exits 0 (healthy), 1 (unhealthy: not
running, stale, stopped, failed or database unreachable) or 2 (degraded: running, but the backlog
crossed an alert threshold).

The notifier loads :class:`~visioniq.core.config.NotifierSettings` and needs only the database
URL, the SMTP settings, ``VISIONIQ_PUBLIC_APP_URL`` and ``VISIONIQ_EMAIL_FROM``. It never holds
``VISIONIQ_SECRET_KEY``: production refuses to start if it is configured, and in development it is
discarded at startup with a warning. It never connects to Redis. SIGTERM or SIGINT stops it
after the current email (bounded by the send deadline).
"""

import argparse
import json
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from types import FrameType

from sqlalchemy.exc import SQLAlchemyError

from visioniq.core.config import (
    ConfigurationError,
    NotifierSettings,
    ProcessRole,
    get_notifier_settings,
)
from visioniq.core.logging import configure_logging, get_logger
from visioniq.db.notify import OUTBOX_CHANNEL, Listener, listen_engine
from visioniq.db.session import create_sync_engine, create_sync_session_factory
from visioniq.modules.notifications import repository
from visioniq.modules.notifications.deadline import DEFAULT_TIMING, DispatchTiming
from visioniq.modules.notifications.dispatcher import Dispatcher
from visioniq.modules.notifications.email import create_sender, sender_address
from visioniq.modules.notifications.health import (
    BacklogMonitor,
    HeartbeatWriter,
    NotifierState,
    Thresholds,
    evaluate,
    read_heartbeat,
    utcnow,
)

logger = get_logger(__name__)

HOUSEKEEPING_INTERVAL_S = 3600.0
ERROR_BACKOFF_S = 5.0
APPLICATION_NAME = "visioniq-notifier"


def dispatch_cap(settings: NotifierSettings) -> repository.DispatchCap | None:
    spec = settings.email_dispatch_limit
    return None if spec is None else repository.DispatchCap(spec.limit, spec.window_s)


def build_dispatcher(
    settings: NotifierSettings, *, timing: DispatchTiming = DEFAULT_TIMING
) -> Dispatcher:
    if settings.process_role is not ProcessRole.NOTIFIER:
        # Other settings classes do not apply the notifier's production rules (SMTP over TLS,
        # https links, a valid sender).
        raise TypeError(f"the notifier needs NotifierSettings, not {type(settings).__name__}")
    if settings.email_backend == "memory":
        raise SystemExit("VISIONIQ_EMAIL_BACKEND=memory cannot deliver email; use smtp or file")
    sender_address(settings.email_from)  # fail at startup, not at the first email
    engine = create_sync_engine(settings, application_name=APPLICATION_NAME)
    return Dispatcher(
        sessions=create_sync_session_factory(engine),
        sender=create_sender(settings, timing=timing),
        public_app_url=settings.public_app_url,
        email_from=settings.email_from,
        timing=timing,
        cap=dispatch_cap(settings),
    )


def run(
    dispatcher: Dispatcher,
    stop: threading.Event,
    *,
    heartbeat: HeartbeatWriter | None = None,
    monitor: BacklogMonitor | None = None,
    idle_wait: Callable[[float], object] | None = None,
) -> None:
    """The send loop. After every pass the heartbeat records success or the database error's
    type; the monitor checks the backlog at its own interval. ``idle_wait`` (default: sleep
    until stopped) waits between empty passes; a NOTIFY listener returns early for new email."""
    wait_idle = idle_wait if idle_wait is not None else stop.wait
    timing = dispatcher.timing
    next_housekeeping = time.monotonic()
    while not stop.is_set():
        try:
            if time.monotonic() >= next_housekeeping:
                dispatcher.housekeeping()
                next_housekeeping = time.monotonic() + HOUSEKEEPING_INTERVAL_S
            claimed = dispatcher.dispatch_once()
            if monitor is not None:
                monitor.maybe_check()
        except SQLAlchemyError as exc:
            # Messages can name hosts; values are hidden. Retry after a pause.
            logger.error("notifier_database_error", error_type=type(exc).__name__)
            if heartbeat is not None:
                heartbeat.failure(type(exc).__name__)
            stop.wait(ERROR_BACKOFF_S)
            continue
        if heartbeat is not None:
            heartbeat.success()
        if not claimed:  # after a claim, look for the next due event straight away
            wait_idle(timing.poll_interval_s)


def drain(dispatcher: Dispatcher, *, limit: int = 500) -> int:
    """Scheduled run (scale-to-zero): housekeeping, then every due email (bounded). Exits after;
    a failed send is retried by the next run (or the long-running notifier) after its backoff."""
    dispatcher.housekeeping()
    sent = 0
    while sent < limit and dispatcher.dispatch_once():
        sent += 1
    return sent


def without_master_secret(settings: NotifierSettings) -> NotifierSettings:
    """Drop ``VISIONIQ_SECRET_KEY`` if one was loaded (development and tests only: production
    settings refuse it), so the notifier never holds the application's master secret."""
    if settings.secret_key is None:
        return settings
    logger.warning("notifier_secret_key_ignored", reason="the notifier does not use it")
    return settings.model_copy(update={"secret_key": None})


def check(settings: NotifierSettings) -> int:
    """Health check (separate process): heartbeat + outbox backlog. Prints one JSON line."""
    heartbeat, heartbeat_problem = read_heartbeat(settings.notifier_heartbeat_file)
    engine = create_sync_engine(settings, application_name=APPLICATION_NAME)
    backlog = None
    try:
        with create_sync_session_factory(engine).begin() as session:
            backlog = repository.backlog(session)
    except SQLAlchemyError as exc:
        logger.error("notifier_check_failed", error_type=type(exc).__name__)
    finally:
        engine.dispose()
    health = evaluate(
        heartbeat,
        backlog,
        now=utcnow(),
        thresholds=Thresholds.from_settings(settings),
        heartbeat_problem=heartbeat_problem,
    )
    sys.stdout.write(json.dumps(health.report(), sort_keys=True) + "\n")
    sys.stdout.flush()
    return health.exit_code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="visioniq.worker.outbox_dispatcher")
    parser.add_argument(
        "--check",
        action="store_true",
        help="health check: heartbeat and outbox backlog (exit 0 healthy, 1 unhealthy, 2 degraded)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="send every due email, then exit (scheduled runs when the notifier scales to zero)",
    )
    args = parser.parse_args(argv)
    try:
        settings = get_notifier_settings()
    except ConfigurationError as exc:
        # One clear line and exit status 1; the message holds no configured values.
        raise SystemExit(f"{parser.prog}: {exc}") from None
    configure_logging(settings)
    settings = without_master_secret(settings)
    if args.check:
        return check(settings)

    timing = replace(DEFAULT_TIMING, poll_interval_s=settings.notifier_poll_s)
    dispatcher = build_dispatcher(settings, timing=timing)
    if args.once:
        sent = drain(dispatcher)
        logger.info("notifier_drained", sent=sent)
        return 0
    heartbeat = HeartbeatWriter(settings.notifier_heartbeat_file)
    previous = heartbeat.start()
    if previous is not None and previous.state in (NotifierState.STARTING, NotifierState.RUNNING):
        # The previous run never recorded a clean stop: killed, crashed hard or lost its host.
        logger.warning(
            "notifier_previous_run_unclean",
            previous_state=previous.state.value,
            previous_beat_at=previous.beat_at.isoformat(),
        )
    monitor = BacklogMonitor(dispatcher.backlog, Thresholds.from_settings(settings))
    stop = threading.Event()

    # Constructed before "notifier_started"; it connects lazily on its first wait.
    listener = Listener(
        listen_engine(settings, application_name=APPLICATION_NAME + "-listen"),
        OUTBOX_CHANNEL,
        stopped=stop.is_set,
    )

    def request_stop(signum: int, _frame: FrameType | None) -> None:
        logger.info("notifier_stopping", signal=signal.Signals(signum).name)
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    logger.info(
        "notifier_started",
        environment=settings.environment.value,
        email_backend=settings.email_backend,
    )
    try:
        run(dispatcher, stop, heartbeat=heartbeat, monitor=monitor, idle_wait=listener.wait)
    except BaseException as exc:
        heartbeat.failed(type(exc).__name__)
        logger.exception("notifier_crashed", error_type=type(exc).__name__)
        raise
    finally:
        listener.close()
    heartbeat.stopped()
    logger.info("notifier_stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
