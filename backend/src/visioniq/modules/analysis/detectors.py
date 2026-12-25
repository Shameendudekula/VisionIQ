"""The detectors analysis jobs may use, and the B9 fake detector.

B9 runs jobs with a **fake detector only** (owner condition): no RF-DETR in the job path until
B10. The fake implements B7's :class:`~visioniq.ml.base.DetectionModel` contract and its output
goes through the same validation (:func:`~visioniq.ml.validation.build_output`). It is
deterministic: three boxes at fixed fractions of the image, so tests can predict exactly what is
stored.

The fake is enabled only by ``VISIONIQ_ANALYSIS_FAKE_DETECTOR_ENABLED``, which production refuses.
Without it, no detector is enabled and submissions are refused.
"""

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from visioniq.core.config import Settings
from visioniq.ml.base import DetectionModel
from visioniq.ml.devices import Device
from visioniq.ml.errors import ModelNotLoadedError
from visioniq.ml.registry import COCO_CLASS_NAMES
from visioniq.ml.types import DetectionOutput, InferenceParams, ModelSpec, Task, Timings
from visioniq.ml.validation import build_output

if TYPE_CHECKING:
    from PIL.Image import Image

FAKE_MODEL_KEY: Final = "detect-fake-v1"

FAKE_SPEC: Final = ModelSpec(
    key=FAKE_MODEL_KEY,
    task=Task.DETECTION,
    display_name="Fake detector (development and tests only)",
    framework="visioniq-fake",
    framework_version="1",
    variant="fake",
    license="VisionIQ test fixture: no model, no weights, no training data",
    approved_use="development-and-tests",
    weights=None,
    input_size=0,
    class_names=COCO_CLASS_NAMES,
    default_params=InferenceParams(confidence=0.5),
)

# (class id, score, x1, y1, x2, y2) as fractions of the image width and height.
_BOXES: Final = (
    (1, 0.92, 0.10, 0.10, 0.50, 0.60),  # person
    (3, 0.61, 0.55, 0.40, 0.95, 0.90),  # car
    (18, 0.30, 0.20, 0.65, 0.35, 0.85),  # dog (below the default threshold)
)


class FakeDetector(DetectionModel):
    def __init__(self, spec: ModelSpec = FAKE_SPEC) -> None:
        super().__init__(spec)
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self, device: Device) -> None:
        self.device, self._loaded = device, True

    def predict(self, images: Sequence["Image"], params: InferenceParams) -> list[DetectionOutput]:
        if not self._loaded:
            raise ModelNotLoadedError(self.spec.key)
        outputs = []
        for image in images:
            started = time.perf_counter()
            width, height = image.size
            boxes = [
                [x1 * width, y1 * height, x2 * width, y2 * height]
                for _, _, x1, y1, x2, y2 in _BOXES
            ]
            elapsed = (time.perf_counter() - started) * 1000
            outputs.append(
                build_output(
                    self.spec.key,
                    width=width,
                    height=height,
                    boxes=boxes,
                    scores=[score for _, score, *_ in _BOXES],
                    class_ids=[class_id for class_id, *_ in _BOXES],
                    class_names=self.spec.class_names,
                    confidence=params.confidence,
                    timings=Timings(preprocess_ms=0.0, inference_ms=elapsed, postprocess_ms=0.0),
                )
            )
        return outputs

    def unload(self) -> None:
        self._loaded = False


def enabled_models(settings: Settings) -> dict[str, ModelSpec]:
    """The detectors jobs may use with these settings. B9: the fake, outside production only."""
    return {FAKE_MODEL_KEY: FAKE_SPEC} if settings.analysis_fake_detector_enabled else {}


def create_detector(spec: ModelSpec) -> DetectionModel:
    """The adapter for a job-enabled model (B9: only the fake)."""
    if spec.key != FAKE_MODEL_KEY:
        raise ValueError("only the fake detector runs in jobs before B10")
    return FakeDetector(spec)
