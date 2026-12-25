"""The adapter contract every detector implements (docs/model-registry.md, "Interface").

``predict`` takes upright RGB images (EXIF orientation already applied, as the worker does after
decoding) and returns one validated :class:`DetectionOutput` per image. Calling ``predict`` before
``load`` raises :class:`ModelNotLoadedError`; ``unload`` is idempotent.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

from visioniq.ml.devices import Device
from visioniq.ml.types import DetectionOutput, InferenceParams, ModelSpec

if TYPE_CHECKING:
    from PIL.Image import Image


class DetectionModel(ABC):
    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        self.device: Device | None = None

    @property
    @abstractmethod
    def loaded(self) -> bool: ...

    @abstractmethod
    def load(self, device: Device) -> None:
        """Load the verified weights onto ``device``. Idempotent for the same device."""

    @abstractmethod
    def predict(
        self, images: Sequence["Image"], params: InferenceParams
    ) -> list[DetectionOutput]: ...

    @abstractmethod
    def unload(self) -> None:
        """Release the model and its device memory. Idempotent."""
