"""RF-DETR detection adapter (ADR-0004; docs/model-registry.md). Worker-only.

- **Framework imports happen in** :meth:`RFDETRDetector.load` only: importing this module costs
  nothing and pulls in no PyTorch (tested), so the API process never loads detector weights.
- **Weights** are re-verified against the registry's SHA-256 immediately before loading. They are
  cached under VisionIQ's own file names, which ``rfdetr`` cannot map to a download URL, so it
  never fetches anything; ``rfdetr`` loads checkpoints with ``weights_only=True``.
- **Inputs** are decoded, upright RGB images only, never paths or URLs (``rfdetr``'s ``predict``
  would fetch a URL string).
- **Runtimes:** ``eager`` runs ``rfdetr``'s own model; ``optimized`` runs the predictor that
  ``model.inference(compile=True, batch_size=1)`` builds (TorchScript on CPU, ``torch.compile``
  on MPS), which produces the same boxes to float rounding (measured in B7).
- **Timings (eager):** forward hooks on the network split preprocessing (tensor conversion,
  normalise, resize), the forward pass and post-processing; on MPS the hooks synchronise the
  device, so the forward pass is measured, not just queued. The optimized predictor's compiled
  network is not reachable for hooks, so its whole call is reported as ``inference_ms``
  (``stage_breakdown`` is false).
- **Outputs** go through :func:`visioniq.ml.validation.build_output`; anything that breaks the
  contract fails the prediction.

Use is restricted to development and technical evaluation (ADR-0004, decision 3).
"""

import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from visioniq.ml.base import DetectionModel
from visioniq.ml.devices import Device
from visioniq.ml.errors import (
    DeviceUnavailableError,
    InferenceError,
    ModelLoadError,
    ModelNotLoadedError,
)
from visioniq.ml.types import DetectionOutput, InferenceParams, ModelSpec, Timings
from visioniq.ml.validation import build_output
from visioniq.ml.weights import file_sha256

if TYPE_CHECKING:
    from PIL.Image import Image

_VARIANTS = {"nano": "RFDETRNano", "small": "RFDETRSmall"}
Runtime = Literal["eager", "optimized"]


class RFDETRDetector(DetectionModel):
    def __init__(self, spec: ModelSpec, *, weights_path: Path, runtime: Runtime = "eager") -> None:
        super().__init__(spec)
        if spec.variant not in _VARIANTS:
            raise ModelLoadError(spec.key, "unsupported_variant")
        if spec.weights is None:
            raise ModelLoadError(spec.key, "no_weights_source")
        self._weights_sha256 = spec.weights.sha256
        if runtime not in ("eager", "optimized"):
            raise ModelLoadError(spec.key, "unsupported_runtime")
        self._weights_path = weights_path
        self.runtime: Runtime = runtime
        self._model: Any = None
        self._network: Any = None
        self._marks: dict[str, float] = {}
        self._hooks: list[Any] = []

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def stage_breakdown(self) -> bool:
        """Whether ``Timings`` separate preprocessing, the forward pass and post-processing."""
        return self.runtime == "eager"

    def load(self, device: Device) -> None:
        if self._model is not None:
            if device != self.device:
                raise ModelLoadError(self.spec.key, "already_loaded_on_another_device")
            return
        if file_sha256(self._weights_path) != self._weights_sha256:
            raise ModelLoadError(self.spec.key, "weights_checksum_mismatch")
        import rfdetr
        import torch

        if device == "mps" and not torch.backends.mps.is_available():
            raise DeviceUnavailableError(self.spec.key, "mps")
        model_class = getattr(rfdetr, _VARIANTS[self.spec.variant])
        try:
            model = model_class(pretrain_weights=str(self._weights_path), device=device)
        except Exception as exc:  # framework errors are reported by type, never re-raised raw
            raise ModelLoadError(self.spec.key, type(exc).__name__) from None
        network = _network_of(model)
        if network is None:
            raise ModelLoadError(self.spec.key, "network_not_found")
        network.eval()
        if self.runtime == "optimized":
            try:
                model = model.inference(compile=True, batch_size=1)
            except Exception as exc:
                raise ModelLoadError(self.spec.key, f"optimize_{type(exc).__name__}") from None
        else:
            self._hooks = [
                network.register_forward_pre_hook(self._mark("forward_start")),
                network.register_forward_hook(self._mark("forward_end")),
            ]
        self._model, self._network, self.device = model, network, device

    def _mark(self, name: str) -> Any:
        def hook(*_args: Any) -> None:
            if self.device == "mps":
                import torch

                torch.mps.synchronize()
            self._marks[name] = time.perf_counter()

        return hook

    def predict(self, images: Sequence["Image"], params: InferenceParams) -> list[DetectionOutput]:
        if self._model is None:
            raise ModelNotLoadedError(self.spec.key)
        return [self._predict_one(image, params) for image in images]

    def _predict_one(self, image: "Image", params: InferenceParams) -> DetectionOutput:
        from PIL import Image as PILImage

        if not isinstance(image, PILImage.Image) or image.mode != "RGB":
            raise InferenceError(self.spec.key, "input_must_be_rgb_image")
        width, height = image.size
        self._marks.clear()
        started = time.perf_counter()
        try:
            result = self._model.predict(
                image, threshold=params.confidence, include_source_image=False
            )
        except Exception as exc:
            raise InferenceError(self.spec.key, type(exc).__name__) from None
        returned = time.perf_counter()
        # Optimized runtime: no hooks, so the whole call counts as the forward pass.
        forward_start = self._marks.get("forward_start", started)
        forward_end = self._marks.get("forward_end", returned)
        boxes = result.xyxy.tolist() if result.xyxy is not None else []
        scores = result.confidence.tolist() if result.confidence is not None else []
        class_ids = result.class_id.tolist() if result.class_id is not None else []
        timings = Timings(
            preprocess_ms=(forward_start - started) * 1000,
            inference_ms=(forward_end - forward_start) * 1000,
            postprocess_ms=(returned - forward_end) * 1000,
        )
        output = build_output(
            self.spec.key,
            width=width,
            height=height,
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            class_names=self.spec.class_names,
            confidence=params.confidence,
            timings=timings,
        )
        conversion_ms = (time.perf_counter() - returned) * 1000
        return DetectionOutput(
            width=output.width,
            height=output.height,
            detections=output.detections,
            timings=Timings(
                timings.preprocess_ms, timings.inference_ms, timings.postprocess_ms + conversion_ms
            ),
            dropped_degenerate=output.dropped_degenerate,
            dropped_unnamed_class=output.dropped_unnamed_class,
        )

    def unload(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        if self._model is not None:
            device = self.device
            self._model = self._network = None
            import gc

            gc.collect()
            if device == "mps":
                import torch

                torch.mps.empty_cache()


def _network_of(model: Any) -> Any:
    """The ``torch.nn.Module`` that runs the forward pass inside an ``rfdetr`` model object."""
    import torch

    candidate = getattr(model, "model", None)
    for _ in range(3):
        if isinstance(candidate, torch.nn.Module):
            return candidate
        candidate = getattr(candidate, "model", None)
    return None
