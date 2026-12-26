"""Checkpoints, model loading and a process-wide inference gate.

Only the two checkpoints the application already approves are used, from their official PyTorch
URLs, and each is verified against the SHA-256 pinned in :mod:`visioniq.ml.catalogue` before it
is loaded. ``visioniq.ml.analysis.load`` checks the digest again and loads with
``torch.load(weights_only=True)``. Nothing is downloaded from a visitor-supplied location.
"""

import hashlib
import os
import ssl
import threading
import time
import urllib.request
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from PIL import Image

# visioniq_demo/__init__.py has already put backend/src on sys.path.
from visioniq.ml.catalogue import CLS as CLS  # re-exported for the app
from visioniq.ml.catalogue import DET as DET
from visioniq.ml.catalogue import FILES, SHA256
from visioniq.ml.types import WeightsSource
from visioniq.ml.weights import file_sha256

MODEL_DIR_ENV: Final = "VISIONIQ_DEMO_MODEL_DIR"
THREADS_ENV: Final = "VISIONIQ_DEMO_TORCH_THREADS"
_CHUNK: Final = 1 << 20


@dataclass(frozen=True, slots=True)
class ModelInfo:
    key: str
    name: str
    task: str
    training: str
    source: WeightsSource


MODELS: Final = {
    DET: ModelInfo(
        key=DET,
        name="Faster R-CNN ResNet-50 FPN v2",
        task="Object detection",
        training="COCO 2017 (80 object categories)",
        source=WeightsSource(
            url=f"https://download.pytorch.org/models/{FILES[DET]}",
            sha256=SHA256[FILES[DET]],
            filename=FILES[DET],
            size_bytes=175_221_657,
        ),
    ),
    CLS: ModelInfo(
        key=CLS,
        name="ResNet-50",
        task="Image classification",
        training="ImageNet-1k (1,000 categories)",
        source=WeightsSource(
            url=f"https://download.pytorch.org/models/{FILES[CLS]}",
            sha256=SHA256[FILES[CLS]],
            filename=FILES[CLS],
            size_bytes=102_540_417,
        ),
    ),
}


class ModelUnavailableError(RuntimeError):
    """A checkpoint could not be obtained or verified. The message is safe to show."""


class BusyError(RuntimeError):
    """Too many visitors are waiting for the model."""


def model_dir() -> Path:
    """The cache root. ``hub/checkpoints`` below it holds the files, as in the full app."""
    configured = os.environ.get(MODEL_DIR_ENV)
    root = Path(configured) if configured else Path.home() / ".cache" / "visioniq-demo"
    return root.expanduser().resolve()


def checkpoint_dir() -> Path:
    return model_dir() / "hub" / "checkpoints"


def _verified(path: Path, source: WeightsSource) -> bool:
    return (
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == source.size_bytes
        and file_sha256(path) == source.sha256
    )


def _download(source: WeightsSource, target: Path, timeout_s: float) -> None:
    partial = target.with_name(f".{target.name}.part")
    digest = hashlib.sha256()
    request = urllib.request.Request(  # noqa: S310 - WeightsSource only accepts https:// URLs
        source.url, headers={"User-Agent": "visioniq-demo/1"}
    )
    try:
        fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with (
            os.fdopen(fd, "wb") as handle,
            urllib.request.urlopen(  # noqa: S310
                request, context=ssl.create_default_context(), timeout=timeout_s
            ) as response,
        ):
            size = 0
            for chunk in iter(lambda: response.read(_CHUNK), b""):
                size += len(chunk)
                if size > source.size_bytes:
                    raise ModelUnavailableError("The checkpoint download was larger than expected.")
                digest.update(chunk)
                handle.write(chunk)
        if size != source.size_bytes or digest.hexdigest() != source.sha256:
            raise ModelUnavailableError("The downloaded checkpoint failed its SHA-256 check.")
        partial.rename(target)
    finally:
        partial.unlink(missing_ok=True)


def ensure_checkpoint(key: str, *, timeout_s: float = 120.0) -> Path:
    """The verified checkpoint for ``key``, downloaded once if it is not cached yet."""
    source = MODELS[key].source
    directory = checkpoint_dir()
    path = directory / source.filename
    if path.exists() or path.is_symlink():
        if _verified(path, source):
            return path
        raise ModelUnavailableError(
            f"The cached {MODELS[key].name} checkpoint failed its SHA-256 check."
        )
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        _download(source, path, timeout_s)
    except ModelUnavailableError:
        raise
    except OSError:
        raise ModelUnavailableError(
            f"The {MODELS[key].name} checkpoint could not be downloaded. Please try again later."
        ) from None
    return path


def configure_torch() -> int:
    """Bounded CPU use: a fixed number of intra-op threads (default 2) and one inter-op thread."""
    import torch

    threads = max(1, min(4, int(os.environ.get(THREADS_ENV, "2"))))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # already set in this process
        pass
    return threads


@dataclass(frozen=True, slots=True)
class DetectorMode:
    key: str  # "fast" or "detailed"
    label: str
    live: bool  # the argument visioniq.ml.analysis passes to its loader
    description: str


DETECTOR_MODES: Final = {
    "fast": DetectorMode(
        key="fast",
        label="Fast",
        live=True,
        description="VisionIQ's live-camera configuration: 192-pixel short side, 16 region "
        "proposals. Sub-second on a shared CPU; finds large, clear objects.",
    ),
    "detailed": DetectorMode(
        key="detailed",
        label="Detailed",
        live=False,
        description="VisionIQ's image-analysis configuration: 800-pixel short side, 1,000 region "
        "proposals. Finds more and smaller objects; takes several seconds on a shared CPU.",
    ),
}

_LOADED: set[tuple[str, bool]] = set()


def is_loaded(key: str, *, live: bool = False) -> bool:
    """Whether this server process has loaded ``key`` in this configuration before."""
    return (key, live) in _LOADED


class InferenceGate:
    """One model operation (load or inference) at a time per process, first come, first served.

    PyTorch already uses every configured thread for one image, so running two at once only adds
    memory. At most ``max_waiting`` requests queue behind the running one; a visitor beyond that
    is told to retry at once instead of queueing without limit, and a queued visitor gives up
    after ``timeout_s``. Requests are served in arrival order (a plain lock makes no such promise).
    """

    def __init__(self, max_waiting: int = 5, timeout_s: float = 90.0) -> None:
        self._cond = threading.Condition()
        self._queue: deque[object] = deque()
        self._busy = False
        self.max_waiting = max_waiting
        self.timeout_s = timeout_s

    @property
    def waiting(self) -> int:
        return len(self._queue)

    @contextmanager
    def slot(self) -> Iterator[None]:
        ticket = object()
        with self._cond:
            if len(self._queue) >= self.max_waiting:
                raise BusyError("The demo is busy. Please try again in a few seconds.")
            self._queue.append(ticket)
            deadline = time.monotonic() + self.timeout_s
            try:
                while self._busy or self._queue[0] is not ticket:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise BusyError("The demo is busy. Please try again in a few seconds.")
                    self._cond.wait(remaining)
            except BaseException:
                self._queue.remove(ticket)
                self._cond.notify_all()
                raise
            self._queue.popleft()
            self._busy = True
        try:
            yield
        finally:
            with self._cond:
                self._busy = False
                self._cond.notify_all()


def load_model(key: str, gate: InferenceGate, *, live: bool = False) -> float:
    """Load ``key`` through the application's own loader. Returns the load time in ms.

    ``visioniq.ml.analysis.load`` keeps the two most recently used models; a third evicts the
    least recently used one, which ``infer`` reloads transparently when it is needed again.
    """
    ensure_checkpoint(key)
    os.environ["VISIONIQ_MODEL_CACHE"] = str(model_dir())
    from visioniq.ml import analysis

    with gate.slot():
        start = time.perf_counter()
        try:
            analysis.load(key, live=live)
        except ValueError:
            raise ModelUnavailableError(
                f"The {MODELS[key].name} checkpoint is missing or invalid."
            ) from None
        elapsed = (time.perf_counter() - start) * 1000
    _LOADED.add((key, live))
    return elapsed


@dataclass(frozen=True, slots=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class DetectionResult:
    detections: tuple[Detection, ...]
    timings: dict[str, float]  # pre_ms, inference_ms, post_ms, total_ms from analysis.infer
    mode: str


@dataclass(frozen=True, slots=True)
class Prediction:
    label: str
    score: float


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    predictions: tuple[Prediction, ...]
    timings: dict[str, float]


def detect(
    image: Image.Image, threshold: float, gate: InferenceGate, mode: str = "fast"
) -> DetectionResult:
    from visioniq.ml import analysis

    live = DETECTOR_MODES[mode].live
    with gate.slot():
        result, _, timings = analysis.infer(image, DET, threshold, live=live)
    detections = tuple(
        Detection(
            label=row["label"],
            score=float(row["score"]),
            box=(
                float(row["box"][0]),
                float(row["box"][1]),
                float(row["box"][2]),
                float(row["box"][3]),
            ),
        )
        for row in sorted(result["detections"], key=lambda r: r["score"], reverse=True)
    )
    return DetectionResult(detections=detections, timings=dict(timings), mode=mode)


def classify(image: Image.Image, gate: InferenceGate, k: int = 5) -> ClassificationResult:
    from visioniq.ml import analysis

    with gate.slot():
        result, _, timings = analysis.infer(image, CLS, 0.0, k=k)
    predictions = tuple(
        Prediction(label=row["label"], score=float(row["score"])) for row in result["predictions"]
    )
    return ClassificationResult(predictions=predictions, timings=dict(timings))


def memory_mb() -> dict[str, Any]:
    """Current and peak resident memory of this process, when the platform reports them."""
    import resource

    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    current = None
    try:
        with open("/proc/self/statm") as handle:
            current = int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except OSError:
        pass
    # Linux reports ru_maxrss in KiB, macOS in bytes.
    peak = peak_kb / 1024 if os.uname().sysname == "Linux" else peak_kb / 2**20
    return {"current": current, "peak": peak}
