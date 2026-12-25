"""Errors raised by model code. Messages name the model key and a reason code, never a path,
image content or framework internals."""


class ModelError(Exception):
    """Base class. ``reason`` is a short code suitable for logs and job records."""

    reason = "model_error"

    def __init__(self, model_key: str, detail: str | None = None) -> None:
        self.model_key = model_key
        self.detail = detail
        super().__init__(f"{model_key}: {self.reason}" + (f" ({detail})" if detail else ""))


class UnknownModelError(ModelError):
    reason = "unknown_model"


class DeviceUnavailableError(ModelError):
    reason = "device_unavailable"


class WeightsMissingError(ModelError):
    reason = "weights_missing"


class WeightsChecksumError(ModelError):
    """The weights file does not match the registry's SHA-256: it is never loaded."""

    reason = "weights_checksum_mismatch"


class ModelLoadError(ModelError):
    reason = "model_load_failed"


class ModelNotLoadedError(ModelError):
    reason = "model_not_loaded"


class InferenceError(ModelError):
    reason = "inference_failed"


class InvalidPredictionError(ModelError):
    """The model produced output that breaks the contract (non-finite values, scores outside
    [0, 1], unknown classes, mismatched lengths). Treated as a failed inference, never stored."""

    reason = "invalid_prediction"
