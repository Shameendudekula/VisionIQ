"""Live detection (ADR-0015): the protocol, the live worker, and the WebSocket end to end.

The WebSocket tests run the real app on visioniq_test and Redis database 15, with a real live
worker in a thread serving the development fake detector (no ML packages needed)."""

import asyncio
import contextlib
import io
import json
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from PIL import Image
from redis import Redis as SyncRedis
from redis.asyncio import Redis
from starlette.datastructures import Headers

from tests.auth_support import login, patch_auth_resources, sign_up, sql
from tests.conftest import ALLOWED_ORIGIN, TEST_REDIS_URL, make_settings, running_client
from tests.live_support import (
    AsgiWebSocket,
    RunningWorker,
    delete_live_keys,
    jpeg_frame,
    running_live_worker,
)
from visioniq.core.config import Settings
from visioniq.main import create_app
from visioniq.ml.manager import ModelManager
from visioniq.modules.analysis.detectors import FAKE_MODEL_KEY
from visioniq.modules.live import protocol
from visioniq.modules.live import session as live_session
from visioniq.modules.live.detector import create_model
from visioniq.modules.live.session import CloseCode, choose_worker, origin_allowed
from visioniq.modules.model_catalog.status import ModelReport, WorkerReport
from visioniq.modules.notifications.health import HeartbeatWriter
from visioniq.worker import channel as live_worker
from visioniq.worker.channel import LiveEngine, LiveWorker, decode_frame, live_models

REAL_DETECTOR = "fasterrcnn-resnet50-fpn-v2"


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "email_backend": "memory",
        "live_heartbeat_file": tmp_path / "heartbeat",
        "analysis_fake_detector_enabled": True,
        "model_cache": tmp_path / "models",  # empty: real models report their weights missing
    }
    values.update(overrides)
    return make_settings(tmp_path / "media", **values)


# ── protocol ──────────────────────────────────────────────────


def test_messages_round_trip_with_a_binary_payload() -> None:
    header = {"op": "frame", "session": "s", "seq": 7, "deadline": 1.5}
    payload = jpeg_frame()

    assert protocol.decode(protocol.encode(header, payload)) == (header, payload)
    assert protocol.decode(protocol.encode({"op": "close"})) == ({"op": "close"}, b"")


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"VQL1",
        b"XXXX\x00\x00\x00\x02{}",
        protocol.MAGIC + (10).to_bytes(4, "big") + b"{}",  # longer than the message
        protocol.MAGIC + (2**20).to_bytes(4, "big") + b"{}",  # above the header limit
        protocol.MAGIC + (2).to_bytes(4, "big") + b"[]",  # not an object
        protocol.MAGIC + (3).to_bytes(4, "big") + b"{x}",  # not JSON
    ],
)
def test_malformed_messages_are_refused(data: bytes) -> None:
    with pytest.raises(protocol.ProtocolError):
        protocol.decode(data)


def test_oversized_headers_are_never_encoded() -> None:
    with pytest.raises(protocol.ProtocolError):
        protocol.encode({"x": "a" * protocol.MAX_HEADER_BYTES})


def test_client_frames_carry_a_sequence_number() -> None:
    image = jpeg_frame()
    assert protocol.parse_client_frame(protocol.client_frame(42, image)) == (42, image)
    with pytest.raises(protocol.ProtocolError):
        protocol.parse_client_frame(b"\x00\x00\x00\x01")


def test_image_signatures() -> None:
    webp = io.BytesIO()
    Image.new("RGB", (4, 4)).save(webp, format="WEBP")
    png = io.BytesIO()
    Image.new("RGB", (4, 4)).save(png, format="PNG")
    assert protocol.looks_like_image(jpeg_frame())
    assert protocol.looks_like_image(webp.getvalue())
    assert protocol.looks_like_image(png.getvalue())
    assert not protocol.looks_like_image(b"GIF89a....")
    assert not protocol.looks_like_image(b"")


# ── admission helpers ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("headers", "allowed"),
    [
        ([("origin", ALLOWED_ORIGIN)], True),
        ([], False),
        ([("origin", "null")], False),
        ([("origin", ALLOWED_ORIGIN + ".evil.example")], False),
        ([("origin", ALLOWED_ORIGIN), ("origin", ALLOWED_ORIGIN)], False),
        ([("origin", ALLOWED_ORIGIN), ("sec-fetch-site", "cross-site")], False),
        ([("origin", ALLOWED_ORIGIN), ("sec-fetch-site", "same-origin")], True),
    ],
)
def test_websocket_origin_must_be_exactly_an_allowed_one(
    headers: list[tuple[str, str]], allowed: bool
) -> None:
    raw = [(k.encode(), v.encode()) for k, v in headers]
    assert origin_allowed(Headers(raw=raw), [ALLOWED_ORIGIN]) is allowed


def _report(
    worker: str,
    *,
    role: str = "live",
    weights: str = "verified",
    loaded: bool = False,
    error: str | None = None,
    sessions: int = 0,
) -> WorkerReport:
    return WorkerReport(
        version=1,
        worker_id=worker,
        role=role,
        device="cpu",
        started_at=0,
        reported_at=0,
        models={"m": ModelReport(weights=weights, loaded=loaded, error=error)},
        sessions=sessions,
    )


def test_a_live_worker_is_chosen_only_if_it_can_serve_the_model() -> None:
    assert choose_worker("m", []) is None
    assert choose_worker("m", [_report("a", role="jobs")]) is None
    assert choose_worker("m", [_report("a", weights="missing")]) is None
    assert choose_worker("m", [_report("a", weights="checksum_mismatch")]) is None
    assert choose_worker("m", [_report("a", error="load_failed")]) is None
    assert choose_worker("other", [_report("a")]) is None
    chosen = choose_worker("m", [_report("a", error="x", loaded=True)])
    assert chosen is not None
    assert chosen.worker_id == "a"


def test_workers_with_the_model_loaded_then_fewer_sessions_are_preferred() -> None:
    reports = [
        _report("busy", sessions=5, loaded=True),
        _report("idle", sessions=0),
        _report("calm", sessions=1, loaded=True),
    ]
    chosen = choose_worker("m", reports)
    assert chosen is not None
    assert chosen.worker_id == "calm"


# ── the worker engine ─────────────────────────────────────────


@pytest.fixture
def engine(tmp_path: Path) -> LiveEngine:
    settings = _settings(tmp_path)
    specs = live_models(settings)
    assert FAKE_MODEL_KEY in specs
    assert all(s.task.value == "detection" for s in specs.values())
    manager = ModelManager(specs, lambda spec: create_model(spec, settings.model_cache))
    return LiveEngine(manager, "cpu", max_frame_bytes=64 * 1024, max_frame_pixels=640 * 480)


def _open(engine: LiveEngine, session: str = "s1", **extra: Any) -> dict[str, Any]:
    reply = engine.handle({"op": "open", "session": session, "model": FAKE_MODEL_KEY, **extra}, b"")
    assert reply is not None
    return reply


def test_open_loads_the_model_once_and_frames_are_detected(engine: LiveEngine) -> None:
    opened = _open(engine)
    assert opened["op"] == "opened"
    assert opened["device"] == "cpu"
    assert opened["tracking"] is False
    assert isinstance(opened["load_ms"], float)  # this open loaded the model
    assert _open(engine, "s2")["load_ms"] is None  # already loaded
    assert engine.session_count == 2

    reply = engine.handle({"op": "frame", "session": "s1", "seq": 3}, jpeg_frame(200, 100))
    assert reply is not None
    assert reply["op"] == "result"
    assert reply["seq"] == 3
    assert (reply["width"], reply["height"]) == (200, 100)
    # The fake detector's boxes at the default 0.5 threshold: person (0.92) and car (0.61).
    assert [(d["label"], d["score"], d["track_id"]) for d in reply["detections"]] == [
        ("person", 0.92, None),
        ("car", 0.61, None),
    ]
    assert reply["detections"][0]["box"] == [20.0, 10.0, 100.0, 60.0]
    for key in ("decode_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "cpu_ms"):
        assert reply[key] >= 0
    assert reply["worker_ms"] >= reply["decode_ms"]
    assert reply["rss_mb"] > 0
    assert reply["load_ms"] is None


def test_a_frame_may_change_the_threshold(engine: LiveEngine) -> None:
    _open(engine, confidence=0.5)
    reply = engine.handle(
        {"op": "frame", "session": "s1", "seq": 1, "confidence": 0.7}, jpeg_frame()
    )
    assert reply is not None
    assert [d["label"] for d in reply["detections"]] == ["person"]
    reply = engine.handle({"op": "frame", "session": "s1", "seq": 2}, jpeg_frame())
    assert reply is not None
    assert [d["label"] for d in reply["detections"]] == ["person"]  # the new threshold stays


def test_unusable_frames_never_reach_the_model(engine: LiveEngine) -> None:
    _open(engine)
    big = io.BytesIO()
    Image.new("RGB", (700, 700)).save(big, format="PNG")
    cases = [
        (b"not an image at all", "frame_invalid"),
        (b"\xff\xd8\xff" + b"\x00" * 64, "frame_invalid"),  # a JPEG signature, no JPEG
        (b"\xff\xd8\xff" + b"\x00" * (64 * 1024), "frame_too_large"),  # bytes
        (big.getvalue(), "frame_too_large"),  # pixels (700 x 700 > 640 x 480)
    ]
    for seq, (data, code) in enumerate(cases):
        reply = engine.handle({"op": "frame", "session": "s1", "seq": seq}, data)
        assert reply == {"op": "error", "seq": seq, "code": code}


def test_pixel_limit_is_checked_before_decoding() -> None:
    big = io.BytesIO()
    Image.new("RGB", (100, 100)).save(big, format="JPEG")
    with pytest.raises(live_worker.FrameError) as caught:
        decode_frame(big.getvalue(), max_bytes=10**6, max_pixels=9_999)
    assert caught.value.code == "frame_too_large"
    image = decode_frame(big.getvalue(), max_bytes=10**6, max_pixels=10_000)
    assert image.mode == "RGB"
    assert image.size == (100, 100)


def test_unknown_models_and_sessions(engine: LiveEngine) -> None:
    reply = engine.handle({"op": "open", "session": "x", "model": "nope"}, b"")
    assert reply == {"op": "error", "code": "model_unavailable"}
    reply = engine.handle({"op": "frame", "session": "x", "seq": 1}, jpeg_frame())
    assert reply == {"op": "error", "seq": 1, "code": "session_unknown"}
    _open(engine, "x")
    assert engine.handle({"op": "close", "session": "x"}, b"") is None
    assert engine.session_count == 0
    assert engine.handle({"op": "bogus"}, b"") is None


def test_real_models_without_weights_fail_to_load(engine: LiveEngine) -> None:
    reply = engine.handle({"op": "open", "session": "r", "model": REAL_DETECTOR}, b"")
    assert reply == {"op": "error", "code": "load_failed"}
    assert engine.session_count == 0


def test_idle_sessions_are_forgotten(tmp_path: Path) -> None:
    now = [1000.0]
    settings = _settings(tmp_path)
    manager = ModelManager(
        live_models(settings), lambda spec: create_model(spec, settings.model_cache)
    )
    engine = LiveEngine(
        manager, "cpu", max_frame_bytes=10**6, max_frame_pixels=10**6, clock=lambda: now[0]
    )
    _open(engine, "a")
    now[0] += protocol.IDLE_SESSION_S - 1
    _open(engine, "b")
    assert engine.expire_idle() == 0
    now[0] += 2
    assert engine.expire_idle() == 1
    assert engine.session_count == 1


def test_tracking_needs_the_ml_packages(engine: LiveEngine) -> None:
    try:
        import numpy  # noqa: F401
    except ImportError:
        assert _open(engine, track=True) == {"op": "error", "code": "tracking_unavailable"}
        return
    opened = _open(engine, track=True, fps=10)
    assert opened["tracking"] is True
    ids = []
    for seq in range(3):
        reply = engine.handle({"op": "frame", "session": "s1", "seq": seq}, jpeg_frame())
        assert reply is not None
        ids.append([(d["label"], d["track_id"]) for d in reply["detections"]])
    # The fake detector repeats its boxes: the same objects keep the same IDs.
    assert ids[0] == ids[1] == ids[2]
    assert {label for label, _ in ids[0]} >= {"person", "car"}


# ── the worker's Redis loop ───────────────────────────────────


@pytest.fixture
def sync_redis() -> Iterator[SyncRedis]:
    client = SyncRedis.from_url(TEST_REDIS_URL, socket_timeout=5)
    yield client
    client.close()


def test_worker_loop_replies_on_the_session_list(engine: LiveEngine, sync_redis: SyncRedis) -> None:
    identity = f"test-live-{uuid.uuid4().hex[:8]}"
    session = str(uuid.uuid4())
    queue, reply_key = protocol.queue_key(identity), protocol.reply_key(session)
    clock = [1000.0]
    worker = LiveWorker(sync_redis, engine, worker=identity, wall_clock=lambda: clock[0])
    try:
        sync_redis.lpush(
            queue,
            protocol.encode(
                {"op": "open", "session": session, "model": FAKE_MODEL_KEY, "deadline": 2000}
            ),
        )
        assert worker.poll_once(timeout=1)
        assert 0 < sync_redis.pttl(reply_key) <= protocol.REPLY_TTL_MS  # replies expire
        header, _ = protocol.decode(sync_redis.rpop(reply_key))  # type: ignore[arg-type]
        assert header["op"] == "opened"

        # A request past its deadline is skipped: nobody waits for its answer any more.
        sync_redis.lpush(
            queue,
            protocol.encode(
                {"op": "frame", "session": session, "seq": 1, "deadline": 999}, jpeg_frame()
            ),
        )
        assert worker.poll_once(timeout=1)
        assert worker.skipped == 1
        assert sync_redis.llen(reply_key) == 0

        sync_redis.lpush(queue, b"garbage")  # ignored, never echoed
        assert worker.poll_once(timeout=1)
        assert sync_redis.llen(reply_key) == 0

        sync_redis.lpush(
            queue,
            protocol.encode(
                {"op": "frame", "session": session, "seq": 2, "deadline": 2000}, jpeg_frame()
            ),
        )
        assert worker.poll_once(timeout=1)
        header, _ = protocol.decode(sync_redis.rpop(reply_key))  # type: ignore[arg-type]
        assert header["op"] == "result"
        assert header["seq"] == 2
        assert not worker.poll_once(timeout=0.1)  # nothing queued
    finally:
        sync_redis.delete(queue, reply_key)


def test_live_worker_health_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    settings = _settings(tmp_path)
    assert live_worker.check(settings) == 1  # no heartbeat yet
    assert "heartbeat missing" in capsys.readouterr().out
    heartbeat = HeartbeatWriter(settings.live_heartbeat_file)
    heartbeat.start()
    assert live_worker.check(settings) == 1  # starting
    heartbeat.success()
    assert live_worker.check(settings) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {
        "status": "healthy",
        "problems": [],
    }
    later = datetime.now(UTC) + timedelta(seconds=live_worker.STALE_HEARTBEAT_S + 1)
    assert live_worker.check(settings, now=lambda: later) == 1
    heartbeat.stopped()
    assert live_worker.check(settings) == 1


# ── the WebSocket, end to end ─────────────────────────────────


@dataclass
class LiveApp:
    app: FastAPI
    client: httpx.AsyncClient
    settings: Settings
    user_ids: list[uuid.UUID]
    sockets: list[AsgiWebSocket] = field(default_factory=list)

    async def sign_in(self, email: str = "live@example.com") -> dict[str, str]:
        await sign_up(self.client, email)
        assert (await login(self.client, email)).status_code == 200
        (user_id,) = sql("SELECT id FROM users WHERE email = :e", e=email)[0]
        self.user_ids.append(user_id)
        return self.headers()

    def headers(self, **extra: str) -> dict[str, str]:
        cookie = "; ".join(f"{k}={v}" for k, v in self.client.cookies.items())
        return {"origin": ALLOWED_ORIGIN, "cookie": cookie, **extra}

    @property
    def csrf(self) -> str:
        return self.client.cookies.get("viq_csrf") or ""

    def socket(self, headers: dict[str, str]) -> AsgiWebSocket:
        ws = AsgiWebSocket(self.app, "/api/v1/live/ws", headers)
        self.sockets.append(ws)
        return ws

    async def close_sockets(self) -> None:
        """Disconnect what a test left open, before the app's lifespan ends: a handler
        abandoned mid-query would keep a transaction open and block the next TRUNCATE."""
        for ws in self.sockets:
            if ws.task.done():
                continue
            await ws.disconnect()
            try:
                await asyncio.wait_for(asyncio.shield(ws.task), timeout=5)
            except BaseException:  # cancel whatever did not end on its own
                ws.task.cancel()
                with contextlib.suppress(BaseException):
                    await ws.task


@pytest.fixture
def live_overrides() -> dict[str, Any]:
    """Setting overrides for ``live_app`` (a test parametrizes this name to change them)."""
    return {}


@pytest.fixture
async def live_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redis_client: Redis,
    redis_namespace: str,
    clean_database: None,
    live_overrides: dict[str, Any],
) -> AsyncIterator[LiveApp]:
    patch_auth_resources(monkeypatch, redis_namespace)
    settings = _settings(tmp_path, live_max_sessions_per_user=2, **live_overrides)
    app = create_app(settings)
    async with running_client(app) as client:
        live = LiveApp(app, client, settings, [])
        try:
            yield live
        finally:
            await live.close_sockets()
    delete_live_keys(live.user_ids)


@pytest.fixture
def live_worker_thread(live_app: LiveApp) -> Iterator[RunningWorker]:
    with running_live_worker(live_app.settings) as running:
        yield running


def _start(live: LiveApp, **extra: Any) -> dict[str, Any]:
    return {
        "type": "start",
        "model_key": FAKE_MODEL_KEY,
        "confidence": 0.5,
        "track": False,
        "target_fps": 10,
        "csrf": live.csrf,
        **extra,
    }


async def test_a_foreign_origin_is_refused_at_the_handshake(live_app: LiveApp) -> None:
    headers = await live_app.sign_in()
    for bad in ({**headers, "origin": "https://evil.example"}, {"cookie": headers["cookie"]}):
        ws = live_app.socket(bad)
        message = await ws.connect()
        assert message == {"type": "websocket.close", "code": int(CloseCode.POLICY), "reason": ""}
        await asyncio.wait_for(ws.task, 5)


async def test_without_a_session_the_socket_is_closed_with_401(live_app: LiveApp) -> None:
    ws = live_app.socket({"origin": ALLOWED_ORIGIN, "cookie": "viq_session=forged"})
    assert (await ws.connect())["type"] == "websocket.accept"
    error = await ws.json()
    assert error["type"] == "error"
    assert error["code"] == "unauthenticated"
    assert error["fatal"]
    assert await ws.closed() == CloseCode.UNAUTHENTICATED


@pytest.mark.parametrize(
    ("start", "code", "close"),
    [
        ({"csrf": "v1.bad.token"}, "csrf_invalid", CloseCode.FORBIDDEN),
        ({"model_key": "no-such-model"}, "model_unknown", CloseCode.BAD_MESSAGE),
        (
            {"model_key": "rgb-kmeans-4"},
            "model_task_mismatch",
            CloseCode.BAD_MESSAGE,
        ),
        ({"model_key": REAL_DETECTOR}, "model_offline", CloseCode.UNAVAILABLE),
        ({"confidence": 2}, "start_expected", CloseCode.BAD_MESSAGE),
        ({"type": "config"}, "start_expected", CloseCode.BAD_MESSAGE),
    ],
)
async def test_bad_starts_are_refused_with_a_reason(
    live_app: LiveApp,
    live_worker_thread: RunningWorker,
    start: dict[str, Any],
    code: str,
    close: CloseCode,
) -> None:
    ws = live_app.socket(await live_app.sign_in())
    assert (await ws.connect())["type"] == "websocket.accept"
    await ws.send_json(_start(live_app, **start))
    error = await ws.until("error")
    assert error["code"] == code
    assert error["fatal"] is True
    assert error["message"]
    stopped = await ws.until("stopped")
    assert stopped["reason"] == code
    assert stopped["frames"] == 0
    assert await ws.closed() == close


async def test_without_a_live_worker_even_the_fake_is_offline(live_app: LiveApp) -> None:
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_start(live_app))
    assert (await ws.until("error"))["code"] == "model_offline"
    assert await ws.closed() == CloseCode.UNAVAILABLE


async def test_a_live_session_detects_frames_and_records_measurements(
    live_app: LiveApp, live_worker_thread: RunningWorker
) -> None:
    ws = live_app.socket(await live_app.sign_in())
    assert (await ws.connect())["type"] == "websocket.accept"
    await ws.send_json(_start(live_app))
    assert (await ws.json())["type"] == "loading"
    ready = await ws.json()
    assert ready["type"] == "ready"
    assert ready["model_key"] == FAKE_MODEL_KEY
    assert ready["device"] == "cpu"
    assert ready["tracking"] is False
    assert ready["max_frame_bytes"] == live_app.settings.live_max_frame_bytes
    assert live_worker_thread.engine.session_count == 1
    # The session holds one of the user's slots.
    redis = live_worker_thread.redis
    assert redis.zcard(protocol.users_key(live_app.user_ids[0])) == 1

    for seq in range(1, 4):
        await ws.send_bytes(protocol.client_frame(seq, jpeg_frame(320, 240)))
        result = await ws.until("result")
        assert result["seq"] == seq
        assert (result["width"], result["height"]) == (320, 240)
        assert [d["label"] for d in result["detections"]] == ["person", "car"]
        assert result["counts"] == {"person": 1, "car": 1}
        assert result["unique"] is None  # no tracking
        timings = result["timings"]
        assert timings["model_ms"] == pytest.approx(
            timings["preprocess_ms"] + timings["inference_ms"] + timings["postprocess_ms"]
        )
        assert timings["server_ms"] >= timings["worker_ms"] >= 0
        assert result["frames"] == seq
        assert result["dropped"] == 0

    await ws.send_json({"type": "stop"})
    stopped = await ws.until("stopped")
    assert stopped["reason"] == "client"
    assert stopped["frames"] == 3
    assert stopped["dropped"] == 0
    assert stopped["rejected"] == 0
    assert stopped["mean_model_ms"] is not None
    assert stopped["p95_server_ms"] is not None
    assert stopped["measurements"] == 1
    assert await ws.closed() == CloseCode.NORMAL

    rows = sql(
        "SELECT source, task, model_key, device, frames, job_id, wall_ms, p95_ms, load_ms, "
        "cpu_ms, peak_rss_mb FROM run_measurements"
    )
    assert len(rows) == 1
    source, task, model, device, frames, job_id, wall, p95, load, cpu, rss = rows[0]
    assert (source, task, model, device, frames, job_id) == (
        "live",
        "detection",
        FAKE_MODEL_KEY,
        "cpu",
        3,
        None,
    )
    assert wall >= 0
    assert p95 is not None
    assert load is not None
    assert cpu >= 0
    assert rss > 0
    # The worker forgot the session and the slot is free again.
    await asyncio.sleep(0.3)
    assert live_worker_thread.engine.session_count == 0
    assert redis.zcard(protocol.users_key(live_app.user_ids[0])) == 0

    # Performance Lab sees the live measurement.
    summary = await live_app.client.get("/api/v1/performance/summary?source=live")
    assert summary.status_code == 200
    assert summary.json()["overall"]["frames"] == 3


async def test_frames_arriving_while_one_is_processed_replace_it(
    live_app: LiveApp, live_worker_thread: RunningWorker
) -> None:
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_start(live_app))
    await ws.until("ready")
    for seq in range(1, 6):
        await ws.send_bytes(protocol.client_frame(seq, jpeg_frame()))
    await ws.send_json({"type": "stop"})
    stopped = await ws.until("stopped")
    # Every frame was either processed or dropped in favour of a newer one, never queued up.
    assert stopped["frames"] + stopped["dropped"] == 5
    assert stopped["dropped"] >= 1
    assert await ws.closed() == CloseCode.NORMAL


async def test_unusable_frames_are_reported_and_the_session_continues(
    live_app: LiveApp, live_worker_thread: RunningWorker
) -> None:
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_start(live_app, confidence=0.7))
    await ws.until("ready")
    await ws.send_bytes(protocol.client_frame(1, b"GIF89a not accepted"))
    error = await ws.until("error")
    assert error == {"type": "error", "code": "frame_invalid", "seq": 1, "fatal": False}
    await ws.send_bytes(protocol.client_frame(2, b"\xff\xd8\xff" + b"\x00" * 100))
    error = await ws.until("error")  # passes the signature check, fails to decode in the worker
    assert error["code"] == "frame_invalid"
    assert error["seq"] == 2
    await ws.send_bytes(b"\x00\x01")
    assert (await ws.until("error"))["code"] == "frame_invalid"
    await ws.send_text("{not json")
    assert (await ws.until("error"))["code"] == "message_invalid"

    await ws.send_bytes(protocol.client_frame(3, jpeg_frame()))
    result = await ws.until("result")
    assert result["seq"] == 3
    assert [d["label"] for d in result["detections"]] == ["person"]
    assert result["rejected"] == 3

    # The threshold can change mid-session.
    await ws.send_json({"type": "config", "confidence": 0.5})
    await ws.send_bytes(protocol.client_frame(4, jpeg_frame()))
    result = await ws.until("result")
    assert [d["label"] for d in result["detections"]] == ["person", "car"]
    await ws.send_json({"type": "stop"})
    assert (await ws.until("stopped"))["rejected"] == 3
    assert await ws.closed() == CloseCode.NORMAL


async def test_sessions_per_user_are_limited(
    live_app: LiveApp, live_worker_thread: RunningWorker
) -> None:
    headers = await live_app.sign_in()
    first, second = live_app.socket(headers), live_app.socket(headers)
    for ws in (first, second):
        await ws.connect()
        await ws.send_json(_start(live_app))
        await ws.until("ready")
    third = live_app.socket(headers)
    await third.connect()
    await third.send_json(_start(live_app))
    assert (await third.until("error"))["code"] == "live_session_limit"
    assert await third.closed() == CloseCode.SESSION_LIMIT

    await first.disconnect()  # a closed tab frees its slot
    await asyncio.wait_for(first.task, 10)
    fourth = live_app.socket(headers)
    await fourth.connect()
    await fourth.send_json(_start(live_app))
    await fourth.until("ready")
    for ws in (second, fourth):
        await ws.send_json({"type": "stop"})
        assert await ws.closed() == CloseCode.NORMAL


async def test_idle_sessions_end(
    live_app: LiveApp, live_worker_thread: RunningWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live_session, "IDLE_LIMIT_S", 0.3)
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_start(live_app))
    await ws.until("ready")
    assert (await ws.until("error"))["code"] == "idle"
    assert await ws.closed() == CloseCode.TIME_LIMIT


async def test_a_revoked_sign_in_ends_the_session(
    live_app: LiveApp, live_worker_thread: RunningWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live_session, "REAUTH_INTERVAL_S", 0.0)
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_start(live_app))
    await ws.until("ready")
    await ws.send_bytes(protocol.client_frame(1, jpeg_frame()))
    await ws.until("result")
    sql("UPDATE sessions SET revoked_at = now()")
    await ws.send_bytes(protocol.client_frame(2, jpeg_frame()))
    assert (await ws.until("error"))["code"] == "session_revoked"
    assert await ws.closed() == CloseCode.UNAUTHENTICATED


@pytest.mark.parametrize("live_overrides", [{"live_frame_timeout_s": 0.5}])
async def test_a_worker_that_stops_answering_ends_the_session(
    live_app: LiveApp, sync_redis: SyncRedis
) -> None:
    with running_live_worker(live_app.settings) as running:
        ws = live_app.socket(await live_app.sign_in())
        await ws.connect()
        await ws.send_json(_start(live_app))
        await ws.until("ready")
    try:
        # The worker thread has stopped: the next frame gets no answer.
        await ws.send_bytes(protocol.client_frame(1, jpeg_frame()))
        assert (await ws.until("error"))["code"] == "worker_timeout"
        assert await ws.closed() == CloseCode.UNAVAILABLE
        assert running.worker.handled == 1  # only the open
    finally:
        sync_redis.delete(protocol.queue_key(running.worker_id))


async def test_the_model_lab_shows_live_availability_from_live_workers(
    live_app: LiveApp,
) -> None:
    await live_app.sign_in()

    async def live_state() -> dict[str, Any]:
        response = await live_app.client.get("/api/v1/catalog?task=detection")
        assert response.status_code == 200
        items = {i["key"]: i for i in response.json()["items"]}
        return {k: (i["jobs"]["available"], i["live"]["available"]) for k, i in items.items()}

    state = await live_state()
    assert state[FAKE_MODEL_KEY] == (True, False)
    assert state[REAL_DETECTOR] == (False, False)
    with running_live_worker(live_app.settings):
        state = await live_state()
        assert state[FAKE_MODEL_KEY] == (True, True)
        assert state[REAL_DETECTOR] == (False, False)  # weights missing: never shown available
        workers = (await live_app.client.get("/api/v1/system/workers")).json()["workers"]
        assert [w["role"] for w in workers] == ["live"]


async def test_tracking_counts_unique_objects(
    live_app: LiveApp, live_worker_thread: RunningWorker
) -> None:
    pytest.importorskip("numpy")  # ByteTrack runs in the ML environment only
    from visioniq.ml.motion import ByteTracker

    assert ByteTracker is not None
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_start(live_app, track=True))
    ready = await ws.until("ready")
    assert ready["tracking"] is True
    seen = []
    for seq in range(1, 5):
        await ws.send_bytes(protocol.client_frame(seq, jpeg_frame()))
        result = await ws.until("result")
        seen.append({d["label"]: d["track_id"] for d in result["detections"]})
        assert result["unique"] == {"person": 1, "car": 1}
    assert all(ids == seen[0] for ids in seen)  # the same objects keep their IDs
    await ws.send_json({"type": "stop"})
    assert (await ws.until("stopped"))["unique"] == {"person": 1, "car": 1}
    assert await ws.closed() == CloseCode.NORMAL
