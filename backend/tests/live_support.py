"""Live detection test support: an in-process ASGI WebSocket client, and a live worker running
in a thread (fake detector, Redis database 15)."""

import asyncio
import io
import json
import threading
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from PIL import Image
from redis import Redis as SyncRedis

from tests.conftest import TEST_REDIS_URL, assert_is_test_redis
from visioniq.core.config import Settings
from visioniq.ml.manager import ModelManager
from visioniq.modules.live import protocol
from visioniq.modules.live.detector import create_model
from visioniq.modules.model_catalog.status import ModelReport, WorkerReport, report_key
from visioniq.worker.channel import CameraModes, LiveEngine, LiveWorker, live_models
from visioniq.worker.model_status import StatusReporter


def jpeg_frame(
    width: int = 160, height: int = 120, colour: tuple[int, int, int] = (40, 90, 160)
) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()


class AsgiWebSocket:
    """Drives an ASGI app's WebSocket route directly, in the test's event loop."""

    def __init__(self, app: Any, path: str, headers: dict[str, str]) -> None:
        self._to_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._from_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "scheme": "ws",
            "server": ("testserver", 80),
            "client": ("127.0.0.1", 50000),
            "root_path": "",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
            "subprotocols": [],
        }
        self.task = asyncio.create_task(app(scope, self._to_app.get, self._from_app.put))

    async def connect(self) -> dict[str, Any]:
        await self._to_app.put({"type": "websocket.connect"})
        return await self.next()

    async def next(self, wait_s: float = 10.0) -> dict[str, Any]:
        return await asyncio.wait_for(self._from_app.get(), timeout=wait_s)

    async def json(self, wait_s: float = 10.0) -> dict[str, Any]:
        message = await self.next(wait_s)
        assert message["type"] == "websocket.send", message
        decoded: dict[str, Any] = json.loads(message["text"])
        return decoded

    async def send_json(self, value: dict[str, Any]) -> None:
        await self._to_app.put({"type": "websocket.receive", "text": json.dumps(value)})

    async def send_text(self, text: str) -> None:
        await self._to_app.put({"type": "websocket.receive", "text": text})

    async def send_bytes(self, data: bytes) -> None:
        await self._to_app.put({"type": "websocket.receive", "bytes": data})

    async def disconnect(self, code: int = 1001) -> None:
        await self._to_app.put({"type": "websocket.disconnect", "code": code})

    async def until(self, kind: str, wait_s: float = 10.0) -> dict[str, Any]:
        """The next JSON message of type ``kind`` (earlier ones are skipped)."""
        while True:
            message = await self.json(wait_s)
            if message.get("type") == kind:
                return message

    async def closed(self, wait_s: float = 10.0) -> int:
        """Skip messages until the app closes the socket; returns the close code."""
        while True:
            message = await self.next(wait_s)
            if message["type"] == "websocket.close":
                await asyncio.wait_for(self.task, timeout=wait_s)
                return int(message.get("code", 1000))

    async def finish(self) -> None:
        if not self.task.done():
            await self.disconnect()
            await asyncio.wait_for(self.task, timeout=10)


@dataclass
class RunningWorker:
    worker_id: str
    engine: LiveEngine
    worker: LiveWorker
    redis: SyncRedis


@contextmanager
def running_live_worker(
    settings: Settings, *, modes: CameraModes | None = None, verified: Sequence[str] = ()
) -> Iterator[RunningWorker]:
    """A live worker thread with the settings' models (the fake when enabled), reporting itself
    like a real one. Its Redis keys are removed afterwards. ``modes`` replaces the camera-mode
    functions; ``verified`` names models whose weights the report claims are verified."""
    assert_is_test_redis(TEST_REDIS_URL)
    redis = SyncRedis.from_url(TEST_REDIS_URL, socket_timeout=5, socket_connect_timeout=2)
    identity = f"test-live-{uuid.uuid4().hex[:12]}"
    specs = live_models(settings)
    manager = ModelManager(
        specs, lambda spec: create_model(spec, settings.model_cache), max_loaded=2
    )
    engine = LiveEngine(
        manager,
        "cpu",
        max_frame_bytes=settings.live_max_frame_bytes,
        max_frame_pixels=settings.live_max_frame_pixels,
        modes=modes,
    )
    reporter = StatusReporter(
        redis,
        worker=identity,
        role="live",
        device="cpu",
        manager=manager,
        specs=specs,
        models_dir=settings.model_cache,
        interval_s=60,
        sessions=lambda: engine.session_count,
    )
    reporter.publish()
    if verified:
        report = WorkerReport.model_validate_json(redis.get(report_key(identity)) or b"")
        for key in verified:
            report.models[key] = ModelReport(weights="verified")
        redis.set(report_key(identity), report.model_dump_json(), ex=60)
    worker = LiveWorker(redis, engine, worker=identity)
    stop = threading.Event()
    thread = threading.Thread(target=worker.run, args=(stop,), name="live-worker", daemon=True)
    thread.start()
    try:
        yield RunningWorker(identity, engine, worker, redis)
    finally:
        stop.set()
        thread.join(timeout=5)
        redis.delete(report_key(identity), protocol.queue_key(identity))
        redis.close()


def delete_live_keys(user_ids: list[uuid.UUID]) -> None:
    redis = SyncRedis.from_url(TEST_REDIS_URL)
    try:
        keys = [protocol.users_key(u) for u in user_ids]
        keys += list(redis.scan_iter(match=protocol.REPLY_PREFIX + "*", count=500))
        if keys:
            redis.delete(*keys)
    finally:
        redis.close()
