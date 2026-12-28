"""Camera modes over the live socket: ``detect``, ``match`` and ``trained`` run what the per-frame
HTTP endpoint runs, with its frame limits, admission checks and measurements (ADR-0015).

The engine tests drive :class:`LiveEngine` with stand-in mode functions that record what they
were given; the socket tests run the real app and a live worker thread (Redis database 15,
visioniq_test). The real models are compared across both transports in
``test_live_modes_real.py`` (ML environment only)."""

import io
import math
import struct
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image
from redis import Redis as SyncRedis
from starlette.datastructures import Headers

from tests.auth_support import sql
from tests.conftest import TEST_REDIS_URL
from tests.live_support import RunningWorker, jpeg_frame, running_live_worker
from tests.test_live import (  # noqa: F401 - fixtures
    LiveApp,
    _settings,
    live_app,
    live_overrides,
)
from visioniq.ml.catalogue import CLS, DET
from visioniq.ml.manager import ModelManager
from visioniq.modules.live import protocol
from visioniq.modules.live import session as live_session
from visioniq.modules.live.detector import create_model
from visioniq.modules.live.session import CloseCode, StartMessage
from visioniq.modules.media.library import jpeg
from visioniq.worker.channel import CameraModes, LiveEngine, LiveWorker, live_models, mode_frame

EMBEDDING = [math.sin(i) / 32 for i in range(protocol.EMBEDDING_DIMS)]


class FakeModes:
    """Stand-ins for the HTTP frame task's functions, recording every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[int, int], float | None]] = []
        self.images: list[Image.Image] = []
        self.preloaded: list[str] = []
        self.problem: dict[str, str] = {}
        self.fail = False

    def _row(self, label: str, score: float) -> dict[str, Any]:
        return {"box": [1.25, 2.5, 40.75, 30.0], "label": label, "score": score, "label_id": 1}

    def detect(self, image: Image.Image, threshold: float) -> tuple[dict[str, Any], dict[str, Any]]:
        self._seen("detect", image, threshold)
        rows = [
            r for r in (self._row("person", 0.91), self._row("cup", 0.4)) if r["score"] >= threshold
        ]
        result = {"detections": rows, "count": len(rows), "unconfirmed": 1}
        return result, {"pre_ms": 1.0, "inference_ms": 20.0, "post_ms": 2.0, "total_ms": 23.0}

    def match(self, image: Image.Image) -> dict[str, Any]:
        self._seen("match", image, None)
        return {
            "embedding": [float(struct.unpack("<f", struct.pack("<f", v))[0]) for v in EMBEDDING],
            "prediction": {"label": "coffee mug", "score": 0.6, "margin": 0.3},
            "pre_ms": 1.5,
            "inference_ms": 30.0,
            "post_ms": 0.5,
        }

    def trained(self, image: Image.Image, threshold: float) -> dict[str, Any]:
        self._seen("trained", image, threshold)
        rows = [{"box": [0, 0, 10, 10], "label": "stapler", "score": 0.8}]
        return {"detections": rows, "count": 1, "pre_ms": 0.1, "inference_ms": 9.0, "post_ms": 0.2}

    def _seen(self, mode: str, image: Image.Image, threshold: float | None) -> None:
        if self.fail:
            raise RuntimeError("model failed")
        self.calls.append((mode, image.size, threshold))
        self.images.append(image)

    def ready(self, mode: str) -> str | None:
        return self.problem.get(mode)

    def preload(self, mode: str) -> None:
        self.preloaded.append(mode)

    def modes(self) -> CameraModes:
        return CameraModes(self.detect, self.match, self.trained, self.ready, self.preload)


@pytest.fixture
def fakes() -> FakeModes:
    return FakeModes()


@pytest.fixture
def engine(tmp_path: Path, fakes: FakeModes) -> LiveEngine:
    settings = _settings(tmp_path)
    specs = live_models(settings)
    manager = ModelManager(specs, lambda spec: create_model(spec, settings.model_cache))
    return LiveEngine(
        manager,
        "cpu",
        max_frame_bytes=1024 * 1024,
        max_frame_pixels=1920 * 1080,
        modes=fakes.modes(),
    )


def _open(engine: LiveEngine, mode: str, session: str = "m1", **extra: Any) -> dict[str, Any]:
    header = {"op": "open", "session": session, "model": DET, "mode": mode, **extra}
    reply = engine.handle(header, b"")
    assert reply is not None
    return reply


def _frame(
    engine: LiveEngine, data: bytes, seq: int = 1, session: str = "m1", **extra: Any
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    reply = engine.handle({"op": "frame", "session": session, "seq": seq, **extra}, data)
    assert reply is not None
    payload = reply.pop("_payload", None)
    return reply, protocol.decode_body(payload) if payload is not None else None


# ── the protocol ──────────────────────────────────────────────


def test_result_bodies_round_trip_and_descriptors_are_lossless() -> None:
    exact = [struct.unpack("<f", struct.pack("<f", v))[0] for v in EMBEDDING]
    body = {"detections": [{"label": "cup"}], "embedding": exact, "prediction": {"label": "mug"}}
    encoded = protocol.encode_body(body)
    assert len(encoded) < 16 * 1024  # 2,048 floats as base64 float32, not as JSON numbers
    assert protocol.decode_body(encoded) == body


@pytest.mark.parametrize(
    "payload", [b"", b"[]", b"{not json", b'{"embedding_f32":"!!"}', b'{"embedding_f32":"AAA="}']
)
def test_malformed_result_bodies_are_refused(payload: bytes) -> None:
    with pytest.raises(protocol.ProtocolError):
        protocol.decode_body(payload)


# ── frames are prepared exactly as the HTTP endpoint prepares them ───


def _http_prepared(data: bytes) -> Image.Image:
    """What POST /api/v1/live hands the frame task: jpeg() then a quality-88 JPEG, reopened."""
    upload = UploadFile(
        io.BytesIO(data), size=len(data), headers=Headers({"content-type": "image/jpeg"})
    )
    buffer = io.BytesIO()
    jpeg(upload, 640 * 480).save(buffer, "JPEG", quality=88)
    return Image.open(io.BytesIO(buffer.getvalue()), formats=["JPEG"]).convert("RGB")


def _photo(width: int, height: int) -> bytes:
    image = Image.effect_mandelbrot((width, height), (-2, -1.2, 1, 1.2), 40).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=82)
    return buffer.getvalue()


@pytest.mark.parametrize("size", [(480, 360), (320, 320), (640, 480)])
def test_mode_frames_have_the_same_pixels_as_http_frames(size: tuple[int, int]) -> None:
    data = _photo(*size)
    ours = mode_frame(data, max_bytes=1024 * 1024)
    theirs = _http_prepared(data)
    assert ours.mode == theirs.mode == "RGB"
    assert ours.size == theirs.size == size
    assert ours.tobytes() == theirs.tobytes()


def test_mode_frames_are_refused_where_http_frames_are() -> None:
    too_big = _photo(800, 600)
    with pytest.raises(HTTPException) as refused:
        _http_prepared(too_big)
    assert refused.value.status_code == 413
    with pytest.raises(Exception, match="frame_too_large"):
        mode_frame(too_big, max_bytes=1024 * 1024)
    png = io.BytesIO()
    Image.new("RGB", (32, 32)).save(png, "PNG")
    for data in (png.getvalue(), b"\xff\xd8\xff" + b"\x00" * 64, b"GIF89a"):
        with pytest.raises(Exception, match="frame_invalid"):
            mode_frame(data, max_bytes=1024 * 1024)
    with pytest.raises(Exception, match="frame_too_large"):
        mode_frame(jpeg_frame(), max_bytes=100)


# ── the worker ────────────────────────────────────────────────


def test_a_detect_session_runs_the_corroborated_detector(
    engine: LiveEngine, fakes: FakeModes
) -> None:
    opened = _open(engine, "detect", confidence=0.3)
    assert opened["op"] == "opened"
    assert opened["mode"] == "detect"
    assert opened["tracking"] is False
    assert opened["load_ms"] >= 0
    assert fakes.preloaded == ["detect"]
    reply, body = _frame(engine, _photo(480, 360))
    assert reply["op"] == "result"
    assert reply["seq"] == 1
    assert (reply["width"], reply["height"]) == (480, 360)
    assert (reply["preprocess_ms"], reply["inference_ms"], reply["postprocess_ms"]) == (1, 20, 2)
    assert reply["body_bytes"] > 0
    assert body is not None
    assert [d["label"] for d in body["detections"]] == ["person", "cup"]
    assert all(d["track_id"] is None for d in body["detections"])
    assert body["detections"][0]["box"] == [1.25, 2.5, 40.75, 30.0]  # unrounded, as over HTTP
    assert body["unconfirmed"] == 1
    assert fakes.calls == [("detect", (480, 360), 0.3)]

    # The threshold may change mid-session, over the whole 0-1 range of the HTTP endpoint.
    _, body = _frame(engine, _photo(480, 360), seq=2, confidence=0.5)
    assert body is not None
    assert [d["label"] for d in body["detections"]] == ["person"]
    _frame(engine, _photo(480, 360), seq=3, confidence=0.0)
    assert fakes.calls[-1][2] == 0.0


def test_a_match_session_returns_the_descriptor_and_class_vote(
    engine: LiveEngine, fakes: FakeModes
) -> None:
    assert _open(engine, "match")["op"] == "opened"
    reply, body = _frame(engine, _photo(320, 320))
    assert reply["op"] == "result"
    assert body is not None
    assert body["detections"] == []
    assert len(body["embedding"]) == protocol.EMBEDDING_DIMS
    assert body["embedding"] == fakes.match(fakes.images[0])["embedding"]
    assert body["prediction"] == {"label": "coffee mug", "score": 0.6, "margin": 0.3}
    assert "unconfirmed" not in body


def test_a_trained_session_runs_the_generated_item_classifier(
    engine: LiveEngine, fakes: FakeModes
) -> None:
    assert _open(engine, "trained", confidence=0)["op"] == "opened"
    _, body = _frame(engine, _photo(480, 360))
    assert body is not None
    assert body["detections"] == [
        {"box": [0, 0, 10, 10], "label": "stapler", "score": 0.8, "track_id": None}
    ]
    assert fakes.calls == [("trained", (480, 360), 0.0)]


def test_camera_modes_are_refused_when_their_models_are_missing(
    engine: LiveEngine, fakes: FakeModes
) -> None:
    fakes.problem = {"match": "checkpoint_unavailable", "trained": "trained_unavailable"}
    assert _open(engine, "match") == {"op": "error", "code": "checkpoint_unavailable"}
    assert _open(engine, "trained") == {"op": "error", "code": "trained_unavailable"}
    assert _open(engine, "segment")["code"] == "model_task_mismatch"
    assert _open(engine, "detect", track=True)["code"] == "model_task_mismatch"
    assert engine.session_count == 0
    assert fakes.preloaded == []


def test_camera_mode_frames_fail_cleanly(engine: LiveEngine, fakes: FakeModes) -> None:
    _open(engine, "detect")
    reply, _ = _frame(engine, _photo(800, 600))
    assert reply == {"op": "error", "seq": 1, "code": "frame_too_large"}
    reply, _ = _frame(engine, b"\x89PNG\r\n\x1a\n" + b"\x00" * 32, seq=2)
    assert reply["code"] == "frame_invalid"
    fakes.fail = True
    reply, _ = _frame(engine, _photo(320, 240), seq=3)
    assert reply == {"op": "error", "seq": 3, "code": "inference_failed"}
    assert fakes.calls == []


def test_a_failed_preload_is_a_load_failure(engine: LiveEngine, fakes: FakeModes) -> None:
    def broken(mode: str) -> None:
        raise OSError("weights unreadable")

    engine._modes = CameraModes(fakes.detect, fakes.match, fakes.trained, fakes.ready, broken)
    assert _open(engine, "detect") == {"op": "error", "code": "load_failed"}


@pytest.fixture
def sync_redis() -> Iterator[SyncRedis]:
    client = SyncRedis.from_url(TEST_REDIS_URL, socket_timeout=5)
    yield client
    client.close()


def test_an_unencodable_reply_becomes_an_error_and_the_worker_keeps_going(
    engine: LiveEngine, sync_redis: SyncRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity = f"test-live-{uuid.uuid4().hex[:8]}"
    session = str(uuid.uuid4())
    queue, reply_key = protocol.queue_key(identity), protocol.reply_key(session)
    worker = LiveWorker(sync_redis, engine, worker=identity, wall_clock=lambda: 1000.0)
    huge = {"op": "result", "seq": 7, "detections": [{"label": "x" * 100}] * 400}
    monkeypatch.setattr(engine, "handle", lambda header, payload: dict(huge))
    try:
        sync_redis.lpush(queue, protocol.encode({"op": "frame", "session": session, "seq": 7}))
        assert worker.poll_once(timeout=1)
        header, _ = protocol.decode(sync_redis.rpop(reply_key))  # type: ignore[arg-type]
        assert header == {"op": "error", "seq": 7, "code": "inference_failed"}
    finally:
        sync_redis.delete(queue, reply_key)


# ── the start message ─────────────────────────────────────────


def _message(**extra: Any) -> dict[str, Any]:
    return {"type": "start", "model_key": DET, "csrf": "t", **extra}


def test_start_messages_for_camera_modes() -> None:
    start = StartMessage.model_validate(_message(mode="detect", confidence=0))
    assert start.track is False
    assert StartMessage.model_validate(_message(mode="match", confidence=1)).confidence == 1
    assert StartMessage.model_validate(_message()).track is True  # unchanged default
    assert StartMessage.model_validate(_message(track=False)).track is False
    for bad in (
        _message(mode="detect", track=True),
        _message(mode="detect", model_key="fake-detector"),
        _message(mode="segment"),
        _message(confidence=0.01),  # the registry detector keeps its 0.05-0.95 range
        _message(confidence=0.99),
        _message(mode="detect", confidence=1.5),
    ):
        with pytest.raises(ValueError):
            StartMessage.model_validate(bad)


# ── end to end over the socket ────────────────────────────────


@pytest.fixture
def mode_worker(live_app: LiveApp, fakes: FakeModes) -> Iterator[RunningWorker]:  # noqa: F811
    with running_live_worker(live_app.settings, modes=fakes.modes(), verified=[DET]) as running:
        yield running


@pytest.fixture
def checkpoints(monkeypatch: pytest.MonkeyPatch) -> dict[str, bool]:
    """The API's checkpoint and training-data checks (the test model cache is empty)."""
    present = {DET: True, CLS: True, "trained": True}
    monkeypatch.setattr(live_session, "available", lambda key: present[key])
    monkeypatch.setattr(live_session, "installed", lambda: present["trained"])
    return present


def _mode_start(live: LiveApp, mode: str, **extra: Any) -> dict[str, Any]:
    return {
        "type": "start",
        "model_key": DET,
        "mode": mode,
        "confidence": 0.5,
        "csrf": live.csrf,
        **extra,
    }


async def test_a_detect_session_over_the_socket_matches_the_http_result_shape(
    live_app: LiveApp,  # noqa: F811
    mode_worker: RunningWorker,
    checkpoints: dict[str, bool],
    fakes: FakeModes,
) -> None:
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_mode_start(live_app, "detect", confidence=0.3))
    ready = await ws.until("ready")
    assert ready["mode"] == "detect"
    assert ready["tracking"] is False
    for seq in (1, 2):
        await ws.send_bytes(protocol.client_frame(seq, _photo(480, 360)))
        result = await ws.until("result")
        assert result["seq"] == seq
        assert [d["label"] for d in result["detections"]] == ["person", "cup"]
        assert result["detections"][0] == {
            "box": [1.25, 2.5, 40.75, 30.0],
            "label": "person",
            "score": 0.91,
            "label_id": 1,
            "track_id": None,
        }
        assert result["unconfirmed"] == 1
        assert result["unique"] is None
        assert result["timings"]["inference_ms"] == 20
        assert "embedding" not in result
    await ws.send_json({"type": "config", "confidence": 0.0})  # 0 is a valid HTTP threshold
    await ws.send_bytes(protocol.client_frame(3, _photo(480, 360)))
    assert (await ws.until("result"))["seq"] == 3
    assert fakes.calls[-1][2] == 0.0
    await ws.send_json({"type": "stop"})
    assert (await ws.until("stopped"))["frames"] == 3
    assert await ws.closed() == CloseCode.NORMAL
    rows = sql("SELECT source, task, model_key, frames FROM run_measurements")
    assert rows == [("live", "detection", DET, 3)]


async def test_a_match_session_carries_the_descriptor_to_the_browser(
    live_app: LiveApp,  # noqa: F811
    mode_worker: RunningWorker,
    checkpoints: dict[str, bool],
    fakes: FakeModes,
) -> None:
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_mode_start(live_app, "match"))
    await ws.until("ready")
    await ws.send_bytes(protocol.client_frame(1, _photo(320, 320)))
    result = await ws.until("result")
    expected = fakes.match(fakes.images[0])["embedding"]
    assert result["embedding"] == expected
    assert all(math.isfinite(v) for v in result["embedding"])
    assert result["prediction"]["label"] == "coffee mug"
    assert result["detections"] == []
    await ws.send_json({"type": "stop"})
    assert await ws.closed() == CloseCode.NORMAL
    rows = sql("SELECT task, model_key, frames FROM run_measurements")
    assert rows == [("item_match", CLS, 1)]


async def test_a_trained_session_records_trained_detections(
    live_app: LiveApp,  # noqa: F811
    mode_worker: RunningWorker,
    checkpoints: dict[str, bool],
) -> None:
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_mode_start(live_app, "trained", confidence=0))
    await ws.until("ready")
    await ws.send_bytes(protocol.client_frame(1, _photo(480, 360)))
    result = await ws.until("result")
    assert [d["label"] for d in result["detections"]] == ["stapler"]
    await ws.send_json({"type": "stop"})
    assert await ws.closed() == CloseCode.NORMAL
    assert sql("SELECT task, model_key FROM run_measurements") == [("trained_detection", DET)]


@pytest.mark.parametrize(
    ("mode", "missing", "code", "message"),
    [
        ("detect", DET, "checkpoint_unavailable", "Live model checkpoint unavailable"),
        ("match", CLS, "checkpoint_unavailable", "Live model checkpoint unavailable"),
        ("trained", "trained", "trained_unavailable", "generated training data is unavailable"),
    ],
)
async def test_camera_modes_without_their_models_are_refused_before_any_worker_is_asked(
    live_app: LiveApp,  # noqa: F811
    mode_worker: RunningWorker,
    checkpoints: dict[str, bool],
    fakes: FakeModes,
    mode: str,
    missing: str,
    code: str,
    message: str,
) -> None:
    checkpoints[missing] = False
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_mode_start(live_app, mode))
    error = await ws.until("error")
    assert error["code"] == code
    assert message in error["message"]
    assert await ws.closed() == CloseCode.UNAVAILABLE
    assert fakes.preloaded == []


async def test_the_worker_refusal_reaches_the_browser(
    live_app: LiveApp,  # noqa: F811
    mode_worker: RunningWorker,
    checkpoints: dict[str, bool],
    fakes: FakeModes,
) -> None:
    fakes.problem = {"trained": "trained_unavailable"}  # the worker's own copy disagrees
    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(_mode_start(live_app, "trained"))
    assert (await ws.until("error"))["code"] == "trained_unavailable"
    assert await ws.closed() == CloseCode.UNAVAILABLE


async def test_registry_sessions_keep_their_threshold_range(
    live_app: LiveApp,  # noqa: F811
    mode_worker: RunningWorker,
) -> None:
    from visioniq.modules.analysis.detectors import FAKE_MODEL_KEY

    ws = live_app.socket(await live_app.sign_in())
    await ws.connect()
    await ws.send_json(
        {"type": "start", "model_key": FAKE_MODEL_KEY, "track": False, "csrf": live_app.csrf}
    )
    await ws.until("ready")
    await ws.send_json({"type": "config", "confidence": 0.01})
    assert (await ws.until("error"))["code"] == "message_invalid"
    await ws.send_json({"type": "stop"})
    assert await ws.closed() == CloseCode.NORMAL


async def test_camera_sessions_are_isolated_between_users(
    live_app: LiveApp,  # noqa: F811
    mode_worker: RunningWorker,
    checkpoints: dict[str, bool],
) -> None:
    first = live_app.socket(await live_app.sign_in("one@example.com"))
    await first.connect()
    await first.send_json(_mode_start(live_app, "detect"))
    await first.until("ready")
    second = live_app.socket(await live_app.sign_in("two@example.com"))
    await second.connect()
    await second.send_json(_mode_start(live_app, "match"))
    await second.until("ready")
    await first.send_bytes(protocol.client_frame(11, _photo(480, 360)))
    await second.send_bytes(protocol.client_frame(22, _photo(320, 320)))
    one, two = await first.until("result"), await second.until("result")
    assert one["seq"] == 11
    assert "embedding" not in one
    assert two["seq"] == 22
    assert len(two["embedding"]) == protocol.EMBEDDING_DIMS
    for ws in (first, second):
        await ws.send_json({"type": "stop"})
        assert await ws.closed() == CloseCode.NORMAL
