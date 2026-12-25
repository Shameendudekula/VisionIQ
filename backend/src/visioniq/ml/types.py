"""Model specifications and normalised outputs (docs/model-registry.md).

Outputs are plain Python values (no NumPy or tensors), so they can be validated, logged as
counts, stored and serialised without importing any framework.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

DEVELOPMENT_ONLY: Final = "development-and-technical-evaluation"


class Task(StrEnum):
    DETECTION = "detection"


@dataclass(frozen=True, slots=True)
class WeightsSource:
    """Where the weights come from and what they must hash to. Downloads use only ``url``; the
    file is verified against ``sha256`` before it is ever loaded."""

    url: str
    sha256: str
    filename: str
    size_bytes: int

    def __post_init__(self) -> None:
        if not self.url.startswith("https://"):
            raise ValueError("weights must be downloaded over HTTPS")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ValueError("sha256 must be 64 lower-case hex characters")
        if "/" in self.filename or self.filename.startswith("."):
            raise ValueError("filename must be a plain file name")


@dataclass(frozen=True, slots=True)
class InferenceParams:
    """``confidence``: detections below it are dropped (0-1)."""

    confidence: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class ModelSpec:
    key: str  # stable identifier, e.g. "detect-rfdetr-nano-coco"
    task: Task
    display_name: str
    framework: str
    framework_version: str  # the package version this spec was verified with
    variant: str  # the framework's own name for the model
    license: str  # code licence, weights licence and training-data provenance (ADR-0011)
    approved_use: str  # ADR-0004 decision 3
    weights: WeightsSource | None  # None only for a model with no downloadable weights (B9 fake)
    input_size: int  # square input edge the model was trained at
    class_names: tuple[str, ...]  # index = class id
    default_params: InferenceParams = field(default_factory=InferenceParams)


@dataclass(frozen=True, slots=True)
class Detection:
    """One box in absolute pixels of the (EXIF-corrected) input image, clipped to it."""

    class_id: int
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class Timings:
    """Milliseconds: decoding/resizing, the forward pass, and conversion to detections."""

    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.inference_ms + self.postprocess_ms


@dataclass(frozen=True, slots=True)
class DetectionOutput:
    width: int
    height: int
    detections: tuple[Detection, ...]
    timings: Timings
    dropped_degenerate: int = 0  # boxes with no area left after clipping
    dropped_unnamed_class: int = 0  # class ids that name no class (unused COCO ids)
