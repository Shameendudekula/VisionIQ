"""Explicit inference-device selection.

``cpu`` and ``mps`` are honoured exactly; asking for ``mps`` where it is unavailable is an error,
never a silent fall-back. ``auto`` picks ``mps`` when available, otherwise ``cpu``. CUDA is not
supported (no CUDA packages are installed; docs/licensing.md, D3).

MPS cannot survive ``fork()``: a worker that uses it must not run under Celery's prefork pool
(ADR-0005, ADR-0013).
"""

from collections.abc import Callable
from typing import Literal

from visioniq.ml.errors import DeviceUnavailableError

Device = Literal["cpu", "mps"]
DeviceRequest = Literal["auto", "cpu", "mps"]


def mps_available() -> bool:
    import torch  # imported only where a model is actually used

    return bool(torch.backends.mps.is_available())


def resolve_device(
    request: DeviceRequest, *, model_key: str, probe: Callable[[], bool] = mps_available
) -> Device:
    if request == "cpu":
        return "cpu"
    available = probe()
    if request == "mps":
        if not available:
            raise DeviceUnavailableError(model_key, "mps")
        return "mps"
    return "mps" if available else "cpu"
