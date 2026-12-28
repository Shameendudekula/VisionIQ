"""The camera modes give the same results over the socket as over HTTP, with the real models.

Needs torch and the verified checkpoints in ``VISIONIQ_MODEL_CACHE`` (and, for ``trained``, the
generated reference bank); skipped otherwise (the CI backend job installs no torch). One camera
frame goes through the HTTP endpoint's preparation and the Celery frame task
(``visioniq.frame``, Redis database 15), and through the live worker's camera-mode session; the
detections, descriptors and class votes must be identical.
"""

import io
import json
import uuid
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch", reason="needs the ML environment")

from fastapi import UploadFile  # noqa: E402
from PIL import Image  # noqa: E402
from redis import Redis as SyncRedis  # noqa: E402
from starlette.datastructures import Headers  # noqa: E402

from tests.conftest import TEST_REDIS_URL, assert_is_test_redis  # noqa: E402
from visioniq.ml.catalogue import CLS, DET, available  # noqa: E402
from visioniq.ml.generated_items import installed  # noqa: E402
from visioniq.ml.manager import ModelManager  # noqa: E402
from visioniq.modules.live import protocol  # noqa: E402
from visioniq.modules.media.library import jpeg  # noqa: E402
from visioniq.worker import live as frame_task  # noqa: E402
from visioniq.worker.channel import LiveEngine  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (available(DET) and available(CLS)), reason="needs the verified checkpoints"
)


SAMPLES = Path(__file__).resolve().parents[2] / "demo" / "samples"


def _camera_frame(name: str, width: int, height: int) -> bytes:
    """A photo from the demo's samples (read only), sized and encoded as the browser does it
    (JPEG quality 0.82); a centre square for item matching."""
    path = SAMPLES / name
    if not path.is_file():
        pytest.skip(f"needs {path}")
    with Image.open(path) as opened:
        photo = opened.convert("RGB")
    if width == height:
        side = min(photo.size)
        left, top = (photo.width - side) // 2, (photo.height - side) // 2
        photo = photo.crop((left, top, left + side, top + side))
    buffer = io.BytesIO()
    photo.resize((width, height), Image.Resampling.BILINEAR).save(buffer, "JPEG", quality=82)
    return buffer.getvalue()


@pytest.fixture
def redis(monkeypatch: pytest.MonkeyPatch) -> SyncRedis:
    assert_is_test_redis(TEST_REDIS_URL)
    client = SyncRedis.from_url(TEST_REDIS_URL, socket_timeout=30)
    monkeypatch.setattr(frame_task, "_client", lambda: client)
    monkeypatch.setattr(frame_task, "touch_activity", lambda *a, **k: None)
    return client


def _over_http(redis: SyncRedis, data: bytes, threshold: float, mode: str) -> dict:
    upload = UploadFile(
        io.BytesIO(data), size=len(data), headers=Headers({"content-type": "image/jpeg"})
    )
    buffer = io.BytesIO()
    jpeg(upload, 640 * 480).save(buffer, "JPEG", quality=88)  # what the endpoint stores
    token = uuid.uuid4().hex
    redis.set("frame:" + token, buffer.getvalue(), ex=30)
    try:
        frame_task.frame.run(token, threshold, mode)
        raw = redis.get("result:" + token)
    finally:
        redis.delete("frame:" + token, "result:" + token, "ready:" + token)
    assert raw is not None
    result: dict = json.loads(raw)
    assert not result.get("failed")
    return result


def _over_socket(data: bytes, threshold: float, mode: str) -> dict:
    engine = LiveEngine(
        ModelManager({}, lambda spec: None),
        "cpu",
        max_frame_bytes=1024 * 1024,
        max_frame_pixels=1920 * 1080,
    )
    opened = engine.handle(
        {"op": "open", "session": "s", "model": DET, "mode": mode, "confidence": threshold}, b""
    )
    assert opened is not None
    assert opened["op"] == "opened", opened
    reply = engine.handle({"op": "frame", "session": "s", "seq": 1}, data)
    assert reply is not None
    assert reply["op"] == "result", reply
    # Through the wire format, as the API receives it.
    header, body = protocol.decode(protocol.encode(reply, reply.pop("_payload")))
    return {**header, **protocol.decode_body(body)}


def _rows(detections: list[dict]) -> list[tuple]:
    return [
        (d["label"], round(d["score"], 6), tuple(round(v, 3) for v in d["box"])) for d in detections
    ]


@pytest.mark.parametrize("name", ["desk.jpg", "street-vehicles.jpg", "cats.jpg", "buffet.jpg"])
@pytest.mark.parametrize("threshold", [0.05, 0.5])
def test_detect_mode_is_identical_on_both_transports(
    redis: SyncRedis, name: str, threshold: float
) -> None:
    data = _camera_frame(name, 480, 360)
    http = _over_http(redis, data, threshold, "detect")
    socket = _over_socket(data, threshold, "detect")
    if threshold < 0.1:  # at 0.5 the small live input may legitimately find nothing
        assert http["detections"], "the photo should give detections (else the check is empty)"
    assert _rows(socket["detections"]) == _rows(http["detections"])
    assert socket["unconfirmed"] == http["unconfirmed"]
    assert all(d["track_id"] is None for d in socket["detections"])


def test_match_mode_is_identical_on_both_transports(redis: SyncRedis) -> None:
    data = _camera_frame("desk.jpg", 320, 320)
    http = _over_http(redis, data, 0.75, "match")
    socket = _over_socket(data, 0.75, "match")
    assert len(socket["embedding"]) == len(http["embedding"]) == 2048
    # float32 values in both: the socket packs them as float32, HTTP sends them as JSON numbers.
    assert np.array_equal(
        np.asarray(socket["embedding"], dtype=np.float32),
        np.asarray(http["embedding"], dtype=np.float32),
    )
    assert socket["prediction"]["label"] == http["prediction"]["label"]
    assert socket["prediction"]["score"] == pytest.approx(http["prediction"]["score"], abs=1e-9)


@pytest.mark.skipif(not installed(), reason="needs the generated reference bank")
def test_trained_mode_is_identical_on_both_transports(redis: SyncRedis) -> None:
    data = _camera_frame("desk.jpg", 480, 360)
    http = _over_http(redis, data, 0.0, "trained")
    socket = _over_socket(data, 0.0, "trained")
    assert http["detections"], "the photo should give detections (else the check is empty)"
    assert _rows(socket["detections"]) == _rows(http["detections"])
