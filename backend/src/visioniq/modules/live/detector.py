"""WebSocket adapter for the same verified local weights and fast inference path."""

from collections.abc import Sequence
from pathlib import Path

from PIL.Image import Image

from visioniq.core.config import Settings
from visioniq.ml.base import DetectionModel
from visioniq.ml.catalogue import DET, FILES, TORCHVISION_VERSION, available, checkpoint
from visioniq.ml.devices import Device
from visioniq.ml.registry import COCO_CLASS_NAMES
from visioniq.ml.types import Detection, DetectionOutput, InferenceParams, ModelSpec, Task, Timings
from visioniq.modules.analysis.detectors import create_detector, enabled_models


def live_models(settings: Settings) -> dict[str, ModelSpec]:
    return {
        DET: ModelSpec(
            key=DET,
            task=Task.DETECTION,
            display_name="Faster R-CNN ResNet-50 FPN V2",
            framework="torchvision",
            framework_version=TORCHVISION_VERSION,
            variant="COCO V1",
            license="Local evaluation only",
            approved_use="local evaluation",
            weights=None,
            input_size=192,
            class_names=COCO_CLASS_NAMES,
        ),
        **enabled_models(settings),
    }


class LiveDetector(DetectionModel):
    def __init__(self, spec: ModelSpec, root: Path) -> None:
        super().__init__(spec)
        self.root = root

    @property
    def loaded(self) -> bool:
        return self.device is not None

    def load(self, device: Device) -> None:
        if (
            device != "cpu"
            or self.root / "hub" / "checkpoints" / FILES[DET] != checkpoint(DET)
            or not available(DET)
        ):
            raise ValueError("Verified detector unavailable")
        from visioniq.ml.analysis import load

        load(DET, live=True)
        self.device = device

    def predict(self, images: Sequence[Image], params: InferenceParams) -> list[DetectionOutput]:
        if not self.loaded:
            raise RuntimeError("Not loaded")
        from visioniq.ml.live_checks import detect_frame

        outputs = []
        for image in images:
            result, t = detect_frame(image, params.confidence)
            boxes = tuple(
                Detection(row["label_id"], row["label"], row["score"], *row["box"])
                for row in result["detections"]
            )
            outputs.append(
                DetectionOutput(
                    image.width,
                    image.height,
                    boxes,
                    Timings(t["pre_ms"], t["inference_ms"], t["post_ms"]),
                )
            )
        return outputs

    def unload(self) -> None:
        if self.loaded:
            from visioniq.ml.analysis import load

            load.cache_clear()
            self.device = None


def create_model(spec: ModelSpec, models_dir: Path) -> DetectionModel:
    if spec.key == DET:
        return LiveDetector(spec, models_dir)
    return create_detector(spec)
