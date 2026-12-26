import hashlib
import io
import os
import stat
import threading
import time
import urllib.request
from pathlib import Path

import pytest
from conftest import requires_weights
from visioniq.ml.catalogue import CLS, DET, FILES, SHA256
from visioniq.ml.types import WeightsSource
from visioniq_demo import images, models

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_sources_are_the_approved_checkpoints() -> None:
    assert set(models.MODELS) == {DET, CLS}
    lines = (REPO_ROOT / ".github/checkpoints.sha256").read_text().splitlines()
    pinned = {name: digest for digest, name in (line.split() for line in lines)}
    for key, info in models.MODELS.items():
        assert info.source.filename == FILES[key]
        assert info.source.sha256 == SHA256[FILES[key]] == pinned[FILES[key]]
        assert info.source.url == f"https://download.pytorch.org/models/{FILES[key]}"


@pytest.fixture
def model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(models.MODEL_DIR_ENV, str(tmp_path))
    return tmp_path / "hub" / "checkpoints"


@pytest.fixture
def tiny_source(monkeypatch: pytest.MonkeyPatch) -> bytes:
    payload = b"verified checkpoint bytes" * 100
    source = WeightsSource(
        url="https://download.pytorch.org/models/tiny.pth",
        sha256=hashlib.sha256(payload).hexdigest(),
        filename="tiny.pth",
        size_bytes=len(payload),
    )
    info = models.ModelInfo(key=CLS, name="Tiny", task="test", training="none", source=source)
    monkeypatch.setitem(models.MODELS, CLS, info)
    return payload


class FakeResponse(io.BytesIO):
    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def serve(monkeypatch: pytest.MonkeyPatch, body: bytes | Exception) -> list[str]:
    requested: list[str] = []

    def urlopen(request: object, **kwargs: object) -> FakeResponse:
        requested.append(request.full_url)  # type: ignore[attr-defined]
        if isinstance(body, Exception):
            raise body
        return FakeResponse(body)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return requested


def test_download_is_verified_and_stored_privately(
    model_dir: Path, tiny_source: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested = serve(monkeypatch, tiny_source)
    path = models.ensure_checkpoint(CLS)
    assert requested == ["https://download.pytorch.org/models/tiny.pth"]
    assert path.read_bytes() == tiny_source
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(model_dir.stat().st_mode) == 0o700
    # A second call uses the verified cache without the network.
    serve(monkeypatch, AssertionError("must not download again"))
    assert models.ensure_checkpoint(CLS) == path


@pytest.mark.parametrize("body", [b"x" * 2500, b"short"], ids=["same-size-wrong-bytes", "short"])
def test_a_bad_download_is_discarded(
    model_dir: Path, tiny_source: bytes, monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    serve(monkeypatch, body)
    with pytest.raises(models.ModelUnavailableError, match="SHA-256"):
        models.ensure_checkpoint(CLS)
    assert list(model_dir.iterdir()) == []


def test_an_oversized_download_is_stopped(
    model_dir: Path, tiny_source: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, tiny_source + b"extra" * 10_000)
    with pytest.raises(models.ModelUnavailableError, match="larger than expected"):
        models.ensure_checkpoint(CLS)
    assert list(model_dir.iterdir()) == []


def test_network_failure_gives_a_safe_message(
    model_dir: Path, tiny_source: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, OSError("connection refused to 10.0.0.1"))
    with pytest.raises(models.ModelUnavailableError) as caught:
        models.ensure_checkpoint(CLS)
    assert "10.0.0.1" not in str(caught.value)
    assert "try again" in str(caught.value)


def test_a_corrupt_cached_file_is_never_replaced_or_loaded(
    model_dir: Path, tiny_source: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir.mkdir(parents=True)
    (model_dir / "tiny.pth").write_bytes(b"corrupt")
    serve(monkeypatch, AssertionError("must not download over a cached file"))
    with pytest.raises(models.ModelUnavailableError, match="failed its SHA-256"):
        models.ensure_checkpoint(CLS)
    assert (model_dir / "tiny.pth").read_bytes() == b"corrupt"


def test_a_symlinked_checkpoint_is_refused(
    model_dir: Path, tiny_source: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "elsewhere.pth"
    real.write_bytes(tiny_source)
    model_dir.mkdir(parents=True)
    os.symlink(real, model_dir / "tiny.pth")
    serve(monkeypatch, AssertionError("must not download"))
    with pytest.raises(models.ModelUnavailableError):
        models.ensure_checkpoint(CLS)


def test_gate_runs_one_operation_at_a_time() -> None:
    gate = models.InferenceGate(max_waiting=5, timeout_s=5)
    active = []
    peak = []
    lock = threading.Lock()

    def work() -> None:
        with gate.slot():
            with lock:
                active.append(1)
                peak.append(len(active))
            time.sleep(0.05)
            with lock:
                active.pop()

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert max(peak) == 1
    assert gate.waiting == 0


def test_gate_bounds_the_queue_and_the_wait() -> None:
    gate = models.InferenceGate(max_waiting=1, timeout_s=0.2)
    entered = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with gate.slot():
            entered.set()
            release.wait(5)

    holder = threading.Thread(target=hold)
    holder.start()
    entered.wait(5)
    started = time.monotonic()
    with pytest.raises(models.BusyError):  # waits, then times out
        with gate.slot():
            pass
    assert 0.15 <= time.monotonic() - started < 2
    waiter_errors: list[Exception] = []

    def wait() -> None:
        try:
            with gate.slot():
                pass
        except models.BusyError as exc:
            waiter_errors.append(exc)

    waiter = threading.Thread(target=wait)
    waiter.start()
    time.sleep(0.05)
    with pytest.raises(models.BusyError):  # the queue is full: refused at once
        with gate.slot():
            pass
    release.set()
    holder.join()
    waiter.join()
    assert gate.waiting == 0


def test_gate_serves_visitors_in_arrival_order() -> None:
    gate = models.InferenceGate(max_waiting=8, timeout_s=5)
    entered = threading.Event()
    release = threading.Event()
    order: list[int] = []

    def hold() -> None:
        with gate.slot():
            entered.set()
            release.wait(5)

    def visit(number: int) -> None:
        with gate.slot():
            order.append(number)

    holder = threading.Thread(target=hold)
    holder.start()
    entered.wait(5)
    visitors = []
    for number in range(6):
        visitor = threading.Thread(target=visit, args=(number,))
        visitor.start()
        visitors.append(visitor)
        deadline = time.monotonic() + 5
        while gate.waiting < number + 1 and time.monotonic() < deadline:
            time.sleep(0.005)  # make the arrival order certain before the next visitor
    assert gate.waiting == 6
    release.set()
    holder.join()
    for visitor in visitors:
        visitor.join()
    assert order == list(range(6))
    assert gate.waiting == 0


def test_gate_is_released_after_an_error() -> None:
    gate = models.InferenceGate(max_waiting=1, timeout_s=0.5)
    with pytest.raises(RuntimeError):
        with gate.slot():
            raise RuntimeError("inference failed")
    with gate.slot():
        pass


def test_thread_count_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setenv(models.THREADS_ENV, "64")
    assert models.configure_torch() == 4
    assert torch.get_num_threads() == 4
    monkeypatch.setenv(models.THREADS_ENV, "2")
    assert models.configure_torch() == 2


def test_a_corrupt_checkpoint_fails_model_initialisation(model_dir: Path) -> None:
    model_dir.mkdir(parents=True)
    (model_dir / FILES[DET]).write_bytes(b"not a checkpoint")
    with pytest.raises(models.ModelUnavailableError, match="failed its SHA-256"):
        models.load_model(DET, models.InferenceGate())


@requires_weights
@pytest.mark.parametrize(
    ("mode", "sample", "expected"),
    [
        ("fast", "street-vehicles.jpg", {"bus", "car"}),
        ("fast", "cats.jpg", {"cat"}),
        ("detailed", "desk.jpg", {"laptop", "keyboard"}),
        ("detailed", "buffet.jpg", {"dining table", "bowl"}),
    ],
)
def test_real_detection_finds_the_expected_objects(
    mode: str, sample: str, expected: set[str], sample_bytes: dict[str, bytes]
) -> None:
    decoded = images.load_image(sample_bytes[sample])
    result = models.detect(decoded.image, 0.05, models.InferenceGate(), mode)
    confident = {d.label for d in result.detections if d.score >= 0.5}
    assert expected <= confident
    width, height = decoded.image.size
    for det in result.detections:
        x1, y1, x2, y2 = det.box
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
        assert 0.05 <= det.score <= 1
    assert result.timings["inference_ms"] > 0
    assert [d.score for d in result.detections] == sorted(
        (d.score for d in result.detections), reverse=True
    )


@requires_weights
def test_real_classification_names_the_cats(sample_bytes: dict[str, bytes]) -> None:
    decoded = images.load_image(sample_bytes["cats.jpg"])
    result = models.classify(decoded.image, models.InferenceGate())
    assert len(result.predictions) == 5
    assert result.predictions[0].label in {"tabby", "tiger cat", "Egyptian cat"}
    scores = [p.score for p in result.predictions]
    assert scores == sorted(scores, reverse=True) and 0 < sum(scores) <= 1


@requires_weights
def test_repeated_and_concurrent_inference_is_stable(sample_bytes: dict[str, bytes]) -> None:
    image = images.load_image(sample_bytes["street-vehicles.jpg"]).image
    gate = models.InferenceGate(max_waiting=8, timeout_s=120)
    first = models.detect(image, 0.05, gate, "fast")
    results: list[models.DetectionResult] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            results.append(models.detect(image, 0.05, gate, "fast"))
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len(results) == 4
    for result in results:
        assert [(d.label, round(d.score, 4)) for d in result.detections] == [
            (d.label, round(d.score, 4)) for d in first.detections
        ]
