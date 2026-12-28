"""Expiring status from the WebSocket worker. Never publish frame data."""

import threading
import time
from collections.abc import Callable
from pathlib import Path

from redis import Redis
from redis.exceptions import RedisError

from visioniq.core.logging import get_logger
from visioniq.ml.catalogue import DET, FILES, valid
from visioniq.ml.manager import ModelManager
from visioniq.ml.types import ModelSpec
from visioniq.modules.model_catalog.status import (
    SNAPSHOT_PREFIX,
    ModelReport,
    WorkerReport,
    report_key,
    report_ttl_s,
    snapshot_of,
)


class StatusReporter:
    def __init__(
        self,
        redis: Redis,
        *,
        worker: str,
        role: str,
        device: str,
        manager: ModelManager,
        specs: dict[str, ModelSpec],
        models_dir: Path,
        interval_s: float,
        sessions: Callable[[], int],
        snapshot: bool = False,
    ) -> None:
        self.redis = redis
        self.worker = worker
        self.role = role
        self.device = device
        self.manager = manager
        self.specs = specs
        self.root = models_dir
        self.interval = interval_s
        self.sessions = sessions
        self.snapshot = snapshot  # on-demand mode: keep capabilities without expiry
        self._last_snapshot: str | None = None
        self.started = time.time()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def publish(self) -> None:
        loaded = dict(self.manager.loaded_keys)
        models = {}
        for key in self.specs:
            state = "not_required"
            if key == DET:
                path = self.root / "hub" / "checkpoints" / FILES[DET]
                try:
                    state = (
                        "verified" if valid(path, path.stat().st_mtime_ns) else "checksum_mismatch"
                    )
                except OSError:
                    state = "missing"
            models[key] = ModelReport(weights=state, loaded=key in loaded)
        report = WorkerReport(
            version=1,
            worker_id=self.worker,
            role=self.role,
            device=self.device,
            started_at=self.started,
            reported_at=time.time(),
            models=models,
            sessions=self.sessions(),
        )
        self.redis.set(
            report_key(self.worker), report.model_dump_json(), ex=report_ttl_s(self.interval)
        )
        if self.snapshot:
            payload = snapshot_of(report)
            if payload != self._last_snapshot:  # written only when capabilities change
                self.redis.set(SNAPSHOT_PREFIX + self.role, payload)
                self._last_snapshot = payload

    def _run(self) -> None:
        while not self.done.is_set():
            try:
                self.publish()
            except RedisError:
                get_logger(__name__).warning("channel_status_failed")
            self.done.wait(self.interval)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.done.set()
        self.thread.join(timeout=6)
        try:
            self.redis.delete(report_key(self.worker))
        except RedisError:
            get_logger(__name__).warning("channel_status_expiring")
