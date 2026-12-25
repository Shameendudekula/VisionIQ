"""The framework-free ML core (batch B7): the output contract, device selection, the model
manager, weights verification, and the rule that the API never imports model code.

None of these tests needs PyTorch; the real RF-DETR adapter is tested in test_ml_rfdetr.py
(``-m model``, in the ML environment)."""

import hashlib
import io
import math
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, ClassVar

import pytest

from visioniq.ml import weights as weights_module
from visioniq.ml.base import DetectionModel
from visioniq.ml.devices import Device, resolve_device
from visioniq.ml.errors import (
    DeviceUnavailableError,
    InvalidPredictionError,
    UnknownModelError,
    WeightsChecksumError,
    WeightsMissingError,
)
from visioniq.ml.manager import ModelManager
from visioniq.ml.registry import REGISTRY
from visioniq.ml.types import (
    DetectionOutput,
    InferenceParams,
    ModelSpec,
    Task,
    Timings,
    WeightsSource,
)
from visioniq.ml.validation import build_output

BACKEND = Path(__file__).resolve().parents[1]
TIMINGS = Timings(1.0, 2.0, 3.0)
NAMES = ("background", "person", "", "car")


def output(**overrides: Any) -> DetectionOutput:
    values: dict[str, Any] = {
        "width": 100,
        "height": 50,
        "boxes": [[10, 5, 30, 25]],
        "scores": [0.9],
        "class_ids": [1],
        "class_names": NAMES,
        "confidence": 0.5,
        "timings": TIMINGS,
    }
    values.update(overrides)
    return build_output("test-model", **values)


# ── output contract ───────────────────────────────────────────


def test_valid_detections_are_kept_sorted_and_labelled() -> None:
    result = output(boxes=[[1, 1, 5, 5], [10, 5, 30, 25]], scores=[0.6, 0.95], class_ids=[3, 1])

    assert [(d.label, d.score) for d in result.detections] == [("person", 0.95), ("car", 0.6)]
    assert result.timings.total_ms == 6.0


def test_boxes_are_clipped_to_the_image_and_degenerate_ones_dropped() -> None:
    result = output(
        boxes=[[-20, -5, 150, 70], [120, 10, 140, 20], [40, 40, 40, 45]],
        scores=[0.9, 0.9, 0.9],
        class_ids=[1, 1, 1],
    )

    assert [(d.x1, d.y1, d.x2, d.y2) for d in result.detections] == [(0.0, 0.0, 100.0, 50.0)]
    assert result.dropped_degenerate == 2


def test_swapped_corners_are_normalised() -> None:
    [detection] = output(boxes=[[30, 25, 10, 5]]).detections
    assert (detection.x1, detection.y1, detection.x2, detection.y2) == (10, 5, 30, 25)


def test_detections_below_the_confidence_threshold_are_dropped() -> None:
    result = output(scores=[0.49], confidence=0.5)
    assert result.detections == ()
    assert result.dropped_degenerate == 0


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"boxes": [[0, 0, math.nan, 1]]}, "non_finite"),
        ({"boxes": [[0, 0, math.inf, 1]]}, "non_finite"),
        ({"scores": [1.5]}, "score_range"),
        ({"scores": [-0.1]}, "score_range"),
        ({"scores": [math.nan]}, "non_finite"),
        ({"class_ids": [7]}, "class_id"),
        ({"class_ids": [-1]}, "class_id"),
        ({"class_ids": [1.5]}, "class_id"),
        ({"scores": [0.9, 0.8]}, "length_mismatch"),
        ({"boxes": [[0, 0, 1]]}, "box_shape"),
        ({"width": 0}, "image_size"),
    ],
)
def test_contract_violations_reject_the_whole_prediction(
    overrides: dict[str, Any], reason: str
) -> None:
    with pytest.raises(InvalidPredictionError) as caught:
        output(**overrides)
    assert caught.value.detail == reason


def test_unnamed_class_ids_are_dropped_and_counted_not_fatal() -> None:
    # Index 2 is in range but names no class, like COCO's unused category ids, which RF-DETR
    # Nano scores near zero (found in B7). The rest of the prediction is kept.
    result = output(
        boxes=[[10, 5, 30, 25], [1, 1, 5, 5], [2, 2, 6, 6]],
        scores=[0.9, 0.8, 0.1],
        class_ids=[1, 2, 2],
        confidence=0.5,
    )

    assert [d.label for d in result.detections] == ["person"]
    assert result.dropped_unnamed_class == 1  # the one below the threshold is not counted


def test_a_low_score_does_not_hide_an_invalid_value() -> None:
    with pytest.raises(InvalidPredictionError):
        output(boxes=[[0, 0, math.nan, 1]], scores=[0.01])


def test_inference_params_bounds() -> None:
    assert InferenceParams().confidence == 0.5
    for value in (-0.01, 1.01):
        with pytest.raises(ValueError, match="confidence"):
            InferenceParams(confidence=value)


# ── devices ───────────────────────────────────────────────────


def test_cpu_is_honoured_without_probing() -> None:
    def must_not_probe() -> bool:
        raise AssertionError("cpu must not probe for MPS")

    assert resolve_device("cpu", model_key="m", probe=must_not_probe) == "cpu"


def test_mps_is_never_a_silent_fallback() -> None:
    assert resolve_device("mps", model_key="m", probe=lambda: True) == "mps"
    with pytest.raises(DeviceUnavailableError):
        resolve_device("mps", model_key="m", probe=lambda: False)


def test_auto_prefers_mps_when_available() -> None:
    assert resolve_device("auto", model_key="m", probe=lambda: True) == "mps"
    assert resolve_device("auto", model_key="m", probe=lambda: False) == "cpu"


# ── manager ───────────────────────────────────────────────────


class FakeModel(DetectionModel):
    loads: ClassVar[list[tuple[str, Device]]] = []
    unloads: ClassVar[list[str]] = []

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self, device: Device) -> None:
        time.sleep(0.05)  # widen the window for concurrent first uses
        self.loads.append((self.spec.key, device))
        self.device, self._loaded = device, True

    def predict(self, images: Any, params: InferenceParams) -> list[DetectionOutput]:
        return []

    def unload(self) -> None:
        if self._loaded:
            self.unloads.append(self.spec.key)
        self._loaded = False


@pytest.fixture
def fake() -> type[FakeModel]:
    FakeModel.loads, FakeModel.unloads = [], []
    return FakeModel


def test_models_load_lazily_and_once_under_concurrency(fake: type[FakeModel]) -> None:
    manager = ModelManager(dict(REGISTRY), fake, max_loaded=2)
    key = next(iter(REGISTRY))
    assert fake.loads == []

    results: list[DetectionModel] = []
    threads = [
        threading.Thread(target=lambda: results.append(manager.get(key, "cpu"))) for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert fake.loads == [(key, "cpu")]
    assert len({id(model) for model in results}) == 1


def test_least_recently_used_model_is_unloaded_beyond_the_limit(fake: type[FakeModel]) -> None:
    nano, small = "detect-rfdetr-nano-coco", "detect-rfdetr-small-coco"
    manager = ModelManager(dict(REGISTRY), fake, max_loaded=1)

    manager.get(nano, "cpu")
    manager.get(small, "cpu")

    assert fake.unloads == [nano]
    assert manager.loaded_keys == [(small, "cpu")]
    manager.unload_all()
    assert fake.unloads == [nano, small]
    assert manager.loaded_keys == []


def test_unknown_models_are_refused(fake: type[FakeModel]) -> None:
    with pytest.raises(UnknownModelError):
        ModelManager(dict(REGISTRY), fake).get("detect-yolo", "cpu")
    with pytest.raises(ValueError, match="max_loaded"):
        ModelManager(dict(REGISTRY), fake, max_loaded=0)


# ── registry ──────────────────────────────────────────────────


def test_registry_holds_exactly_the_approved_models() -> None:
    assert sorted(REGISTRY) == ["detect-rfdetr-nano-coco", "detect-rfdetr-small-coco"]
    for key, spec in REGISTRY.items():
        assert spec.key == key
        assert spec.task is Task.DETECTION
        assert spec.framework == "rfdetr"
        assert spec.approved_use == "development-and-technical-evaluation"
        assert "Objects365" in spec.license
        assert "Apache-2.0" in spec.license
        assert spec.weights is not None
        assert spec.weights.url.startswith("https://")
        assert sum(1 for name in spec.class_names if name) == 80


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("url", "http://example.com/w.pth", "HTTPS"),
        ("sha256", "abc", "sha256"),
        ("filename", "../w.pth", "file name"),
    ],
)
def test_weights_sources_are_validated(field: str, value: str, message: str) -> None:
    values = {
        "url": "https://example.com/w.pth",
        "sha256": "0" * 64,
        "filename": "w.pth",
        "size_bytes": 1,
    }
    values[field] = value
    with pytest.raises(ValueError, match=message):
        WeightsSource(**values)  # type: ignore[arg-type]


# ── weights ───────────────────────────────────────────────────

PAYLOAD = b"fake weights " * 100


def spec_for(payload: bytes) -> ModelSpec:
    base = REGISTRY["detect-rfdetr-nano-coco"]
    source = WeightsSource(
        url="https://example.test/w.pth",
        sha256=hashlib.sha256(payload).hexdigest(),
        filename="w.pth",
        size_bytes=len(payload),
    )
    return ModelSpec(
        **{**{f: getattr(base, f) for f in base.__dataclass_fields__}, "weights": source}
    )


def test_cached_weights_are_verified(tmp_path: Path) -> None:
    spec = spec_for(PAYLOAD)
    with pytest.raises(WeightsMissingError):
        weights_module.verified_weights(spec, tmp_path)
    (tmp_path / "w.pth").write_bytes(PAYLOAD)
    assert weights_module.verified_weights(spec, tmp_path) == tmp_path / "w.pth"
    (tmp_path / "w.pth").write_bytes(PAYLOAD[:-1] + b"!")
    with pytest.raises(WeightsChecksumError):
        weights_module.verified_weights(spec, tmp_path)


class FakeResponse(io.BytesIO):
    def __enter__(self) -> "FakeResponse":
        return self


def test_download_is_verified_before_it_reaches_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = spec_for(PAYLOAD)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: FakeResponse(PAYLOAD))

    path = weights_module.fetch_weights(spec, tmp_path / "models")

    assert path.read_bytes() == PAYLOAD
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert oct((tmp_path / "models").stat().st_mode & 0o777) == "0o700"


def test_a_tampered_download_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = spec_for(PAYLOAD)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: FakeResponse(PAYLOAD + b"x"))

    with pytest.raises(WeightsChecksumError):
        weights_module.fetch_weights(spec, tmp_path)
    assert list(tmp_path.iterdir()) == []


# ── the API never imports model code ──────────────────────────

BLOCKED = ("torch", "torchvision", "rfdetr", "supervision", "av", "transformers", "cv2")
PROBE = f"""
import importlib.abc, sys
BLOCKED = {BLOCKED!r}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError("blocked: " + name)
sys.meta_path.insert(0, Block())
import visioniq.main, visioniq.server, visioniq.worker.app, visioniq.worker.outbox_dispatcher
import visioniq.ml.registry, visioniq.ml.manager, visioniq.ml.validation, visioniq.ml.weights
import visioniq.ml.devices, visioniq.ml.rfdetr_adapter
import visioniq.worker.tasks, visioniq.worker.maintenance, visioniq.modules.analysis.runner
import visioniq.modules.analysis.service, visioniq.modules.analysis.reaper
from tests.conftest import make_settings
from pathlib import Path
visioniq.main.create_app(make_settings(Path(sys.argv[1])))
loaded = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
print("LOADED:" + ",".join(loaded))
"""


def test_api_and_worker_modules_import_no_model_framework(tmp_path: Path) -> None:
    result = subprocess.run(  # noqa: S603 - this interpreter, a fixed script
        [sys.executable, "-c", PROBE, str(tmp_path)],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("LOADED:")
