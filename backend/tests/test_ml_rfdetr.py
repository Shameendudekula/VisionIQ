"""The real RF-DETR adapter (batch B7), with the approved weights. Opt-in and slow:

    UV_PROJECT_ENVIRONMENT=var/ml-venv uv run --group ml pytest -m model tests/test_ml_rfdetr.py

Needs the ML environment, the verified weights in ``backend/var/models`` and the COCO subset
(``scripts/coco_val2017_subset.py prepare``). Pins:

- the output contract on real predictions, on CPU and (when available) MPS;
- weights are verified before loading, and a tampered file is refused;
- nothing is downloaded while loading or predicting (network blocked);
- **PyAV is never imported** while loading or predicting (it is blocked): evidence for keeping it
  out of a production worker image (owner decision A3, docs/production-readiness.md).
"""

import importlib.abc
import json
import shutil
import socket
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch", reason="needs the ML environment (dependency group ml)")

from PIL import Image  # noqa: E402

from visioniq.ml.errors import ModelLoadError, ModelNotLoadedError  # noqa: E402
from visioniq.ml.registry import REGISTRY  # noqa: E402
from visioniq.ml.rfdetr_adapter import RFDETRDetector  # noqa: E402
from visioniq.ml.types import InferenceParams  # noqa: E402
from visioniq.ml.weights import verified_weights, weights_path  # noqa: E402

pytestmark = [
    pytest.mark.model,
    # Framework notices are not VisionIQ's to fix and must not fail these tests: deprecations, and
    # rfdetr's ImportWarning that the `plus` extras are absent (VisionIQ never installs them,
    # ADR-0004).
    pytest.mark.filterwarnings(
        "ignore::DeprecationWarning",
        "ignore::FutureWarning",
        "ignore::UserWarning",
        "ignore::ImportWarning",
        # TorchScript tracing (the optimized CPU predictor) warns about traced control flow.
        "ignore::torch.jit.TracerWarning",
    ),
]

BACKEND = Path(__file__).resolve().parents[1]
CACHE = BACKEND / "var" / "models"
SUBSET = BACKEND / "var" / "datasets" / "coco" / "coco-val2017-subset-v1"
MANIFEST = BACKEND / "evaluation" / "coco-val2017-subset-v1.json"
DEVICES = ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]


class _BlockModules(importlib.abc.MetaPathFinder):
    def __init__(self, *names: str) -> None:
        self.names = names

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> None:
        if name.split(".")[0] in self.names:
            raise ImportError(f"blocked during the test: {name}")


@pytest.fixture
def no_network_and_no_pyav(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("network access is blocked during model tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    for name in [m for m in sys.modules if m == "av" or m.startswith("av.")]:
        monkeypatch.delitem(sys.modules, name)
    blocker = _BlockModules("av")
    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        sys.meta_path.remove(blocker)


def approved_weights(spec: Any) -> Path:
    """The verified, approved weights, which tests never download (module docstring). Absent:
    the test cannot run and says which file it needs; present but altered: it fails."""
    path = weights_path(spec, CACHE)
    if not path.is_file():
        pytest.skip(f"needs the approved weights {path.name} in {CACHE} (never downloaded here)")
    return verified_weights(spec, CACHE)


def sample_images(count: int) -> list[Image.Image]:
    if not SUBSET.is_dir():
        pytest.skip(f"needs the COCO subset in {SUBSET} (scripts/coco_val2017_subset.py prepare)")
    manifest = json.loads(MANIFEST.read_text())
    entries = manifest["images"][:count]
    return [Image.open(SUBSET / entry["file_name"]).convert("RGB") for entry in entries]


@pytest.mark.parametrize("runtime", ["eager", "optimized"])
@pytest.mark.parametrize("key", sorted(REGISTRY))
@pytest.mark.parametrize("device", DEVICES)
def test_real_predictions_satisfy_the_contract(
    key: str, device: str, runtime: str, no_network_and_no_pyav: None
) -> None:
    spec = REGISTRY[key]
    detector = RFDETRDetector(
        spec,
        weights_path=approved_weights(spec),
        runtime=runtime,  # type: ignore[arg-type]
    )
    with pytest.raises(ModelNotLoadedError):
        detector.predict(sample_images(1), InferenceParams())

    detector.load(device)  # type: ignore[arg-type]
    images = sample_images(3)
    outputs = detector.predict(images, InferenceParams(confidence=0.3))

    assert len(outputs) == len(images)
    assert sum(len(output.detections) for output in outputs) > 0
    for image, output in zip(images, outputs, strict=True):
        assert (output.width, output.height) == image.size
        for d in output.detections:
            assert 0 <= d.x1 < d.x2 <= image.width
            assert 0 <= d.y1 < d.y2 <= image.height
            assert 0.3 <= d.score <= 1
            assert d.label == spec.class_names[d.class_id]
        assert output.timings.inference_ms > 0
    assert not any(m == "av" or m.startswith("av.") for m in sys.modules)
    detector.unload()
    detector.unload()  # idempotent
    assert not detector.loaded


def test_a_tampered_weights_file_is_never_loaded(tmp_path: Path) -> None:
    spec = REGISTRY["detect-rfdetr-nano-coco"]
    assert spec.weights is not None
    copy = tmp_path / spec.weights.filename
    shutil.copyfile(approved_weights(spec), copy)
    with copy.open("r+b") as handle:
        handle.seek(1024)
        handle.write(b"\x00" * 16)

    with pytest.raises(ModelLoadError) as caught:
        RFDETRDetector(spec, weights_path=copy).load("cpu")
    assert caught.value.detail == "weights_checksum_mismatch"


def test_inputs_other_than_rgb_images_are_refused() -> None:
    spec = REGISTRY["detect-rfdetr-nano-coco"]
    detector = RFDETRDetector(spec, weights_path=approved_weights(spec))
    detector.load("cpu")
    try:
        for bad in (Image.new("L", (32, 32)), "https://example.com/image.jpg"):
            with pytest.raises(Exception, match="input_must_be_rgb_image"):
                detector.predict([bad], InferenceParams())  # type: ignore[list-item]
    finally:
        detector.unload()
