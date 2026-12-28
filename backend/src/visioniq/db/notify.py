"""Wake-ups from PostgreSQL ``LISTEN``/``NOTIFY`` (migration ``f3a1c9d2b7e4``).

The relay and the notifier keep their tables as the outbox and their claim queries unchanged.
A notification only says "look now": it is never the record of work, so a lost notification
(listener disconnected, database restarted, notification queue full) can delay a dispatch until
the next safety sweep but can never lose or duplicate it.

:class:`Listener` holds one dedicated autocommit connection (``LISTEN`` needs a session; behind a
transaction-mode pooler such as PgBouncer it does not work, so point the process at a direct
endpoint). If the connection fails, :meth:`Listener.wait` reports a wake-up so the caller sweeps,
and reconnects on the next call after a pause.
"""

import time
from collections.abc import Callable
from typing import Any, Final

from sqlalchemy import Engine
from sqlalchemy import create_engine as sa_create_engine
from sqlalchemy.pool import NullPool

from visioniq.core.config import Settings
from visioniq.core.logging import get_logger

JOB_CHANNEL: Final = "visioniq_jobs"
OUTBOX_CHANNEL: Final = "visioniq_outbox"

# The trigger DDL of migration f3a1c9d2b7e4, also attached to the ORM tables (after_create) so a
# schema built from the models (tests) behaves like a migrated one. tests/test_relay.py checks the
# two stay identical.
JOB_FUNCTION_SQL: Final = f"""
CREATE OR REPLACE FUNCTION visioniq_notify_job_queued() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  PERFORM pg_notify('{JOB_CHANNEL}', '');
  RETURN NULL;
END $$
"""
JOB_TRIGGER_SQL: Final = """
CREATE TRIGGER analysis_jobs_notify_queued
AFTER INSERT OR UPDATE OF status, dispatched_at ON analysis_jobs
FOR EACH ROW WHEN (NEW.status = 'queued' AND NEW.dispatched_at IS NULL)
EXECUTE FUNCTION visioniq_notify_job_queued()
"""
OUTBOX_FUNCTION_SQL: Final = f"""
CREATE OR REPLACE FUNCTION visioniq_notify_outbox() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  PERFORM pg_notify('{OUTBOX_CHANNEL}', '');
  RETURN NULL;
END $$
"""
OUTBOX_TRIGGER_SQL: Final = """
CREATE TRIGGER email_outbox_notify_insert
AFTER INSERT ON email_outbox
FOR EACH ROW EXECUTE FUNCTION visioniq_notify_outbox()
"""
_SLICE_S: Final = 1.0  # longest uninterrupted block, so a stop request is seen within a second
_RECONNECT_PAUSE_S: Final = 2.0

logger = get_logger(__name__)


def listen_engine(settings: Settings, *, application_name: str) -> Engine:
    """An engine that never pools: the listening connection is held for the process's life.
    It uses ``VISIONIQ_DATABASE_LISTEN_URL`` when set (a direct endpoint behind a pooler)."""
    return sa_create_engine(
        str(settings.database_listen_url or settings.database_url),
        poolclass=NullPool,
        hide_parameters=True,
        connect_args={
            "application_name": application_name,
            "connect_timeout": settings.database_connect_timeout_s,
        },
    )


class Listener:
    def __init__(
        self,
        engine: Engine,
        channel: str,
        *,
        stopped: Callable[[], bool] = lambda: False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not channel.isidentifier():
            raise ValueError("invalid channel name")
        self._engine = engine
        self._channel = channel
        self._stopped = stopped
        self._clock = clock
        self._raw: Any = None
        self._pg: Any = None
        self._retry_at = 0.0

    @property
    def connected(self) -> bool:
        return self._pg is not None and not self._pg.closed

    def _connect(self) -> bool:
        if self.connected:
            return True
        if self._clock() < self._retry_at:
            return False
        try:
            raw = self._engine.raw_connection()
            pg = raw.driver_connection
            assert pg is not None
            pg.autocommit = True
            pg.execute(f"LISTEN {self._channel}")
        except Exception as exc:
            logger.warning(
                "listen_unavailable", channel=self._channel, error_type=type(exc).__name__
            )
            self._retry_at = self._clock() + _RECONNECT_PAUSE_S
            return False
        self._raw, self._pg = raw, pg
        return True

    def _drop(self, exc: BaseException) -> None:
        logger.warning("listen_lost", channel=self._channel, error_type=type(exc).__name__)
        self.close()
        self._retry_at = self._clock() + _RECONNECT_PAUSE_S

    def wait(self, timeout_s: float) -> bool:
        """Block until a notification arrives (True), ``timeout_s`` passes (False) or ``stopped()``
        becomes true (False). A new or lost connection returns True: notifications may have been
        missed, so the caller should look for work."""
        deadline = self._clock() + max(0.0, timeout_s)
        fresh = not self.connected
        if not self._connect():
            # No listener: sleep in slices (still stoppable), then let the caller sweep.
            while not self._stopped() and self._clock() < deadline:
                time.sleep(min(_SLICE_S, max(0.0, deadline - self._clock())))
            return True
        if fresh:
            return True
        while not self._stopped():
            remaining = deadline - self._clock()
            if remaining <= 0:
                return False
            try:
                got = False
                for _ in self._pg.notifies(timeout=min(_SLICE_S, remaining), stop_after=1):
                    got = True
                if got:
                    self._drain()
                    return True
            except Exception as exc:
                self._drop(exc)
                return True
        return False

    def _drain(self) -> None:
        """Collapse a burst of notifications into one wake-up."""
        try:
            for _ in self._pg.notifies(timeout=0):
                pass
        except Exception as exc:
            self._drop(exc)

    def close(self) -> None:
        raw, self._raw, self._pg = self._raw, None, None
        if raw is not None:
            try:
                raw.close()
            except Exception:  # noqa: BLE001 - closing a broken connection
                pass
