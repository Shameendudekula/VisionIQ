"""An optional ridge classifier fitted in memory from labelled synthetic RPN regions."""

import hashlib
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from visioniq.ml.catalogue import DET, FILES, SHA256, checkpoint
from visioniq.ml.registry import COCO_CLASS_NAMES

LABELS = tuple(label for label in COCO_CLASS_NAMES if label) + (
    "sunscreen",
    "headset",
    "wrapper",
    "tweezers",
)
WIDTH = 1024
MAX_ROWS = 16 * len(LABELS) * 3
FILENAME = "generated-regions-v1.data"
Matrix = NDArray[np.float32]
HEADER = ("VIQ-ROI-1 " + SHA256[FILES[DET]] + " " + ",".join(LABELS) + "\n").encode()
MAX_SIZE = len(HEADER) + 32 + 12 + MAX_ROWS * (WIDTH + 1) * 4


def overlap(box: Matrix, boxes: Matrix) -> Matrix:
    lo = np.maximum(boxes[:, :2], box[:2])
    hi = np.minimum(boxes[:, 2:], box[2:])
    intersection = np.maximum(0, hi - lo).prod(axis=1)
    union = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) + (box[2:] - box[:2]).prod() - intersection
    return np.asarray(intersection / np.maximum(union, 1e-6), dtype=np.float32)


@dataclass(frozen=True)
class RegionFit:
    coefficients: Matrix
    minimum: float
    margin: float

    def detect(self, boxes: Matrix, features: Matrix) -> list[dict[str, Any]]:
        # The ridge response is a ranking score, not a probability.
        if (
            features.shape != (len(boxes), WIDTH)
            or boxes.shape != (len(features), 4)
            or not np.isfinite(features).all()
            or not np.isfinite(boxes).all()
        ):
            raise ValueError("Invalid live regions")
        scores = features @ self.coefficients
        top = scores.argmax(axis=1)
        strength = scores.max(axis=1)
        runner = np.partition(scores, -2, axis=1)[:, -2]
        kept: list[dict[str, Any]] = []
        selected: list[int] = []
        for i in np.argsort(-strength):
            if strength[i] < self.minimum or strength[i] - runner[i] < self.margin:
                continue
            if selected and np.any(overlap(boxes[i], boxes[selected]) > 0.45):
                continue
            selected.append(int(i))
            kept.append(
                dict(
                    box=boxes[i].tolist(),
                    label=LABELS[top[i]],
                    score=float(np.clip(strength[i], 0, 1)),
                )
            )
        return kept


def fit(rows: Matrix, regularization: float, minimum: float, margin: float) -> RegionFit:
    if rows.ndim != 2 or rows.shape[1] != WIDTH + 1 or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError("Invalid training dimensions")
    if not np.isfinite(rows).all() or not (
        0.001 <= regularization <= 10 and 0 < minimum <= 1 and 0 <= margin <= 1
    ):
        raise ValueError("Invalid reference values")
    y, x = rows[:, 0], rows[:, 1:]
    if set(y.tolist()) != set(range(-1, len(LABELS))):
        raise ValueError("Expected complete training coverage and negatives")
    if not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4):
        raise ValueError("Invalid region norms")
    targets = (y[:, None] == np.arange(len(LABELS))).astype(np.float32)
    gram = x.T @ x
    gram.flat[:: WIDTH + 1] += regularization
    # float32 in and out; numpy 2.6 stubs type solve() as float64 (the cast is a no-op).
    coef = np.linalg.solve(gram, x.T @ targets).astype(np.float32, copy=False)
    return RegionFit(coef, minimum, margin)


def pack(rows: Matrix, regularization: float, minimum: float, margin: float) -> bytes:
    raw = struct.pack("<fff", regularization, minimum, margin) + rows.astype("<f4").tobytes()
    return HEADER + hashlib.sha256(raw).digest() + raw


def read_bank(path: Path) -> RegionFit:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_SIZE:
        raise ValueError("Missing or invalid reference bank")
    with path.open("rb") as f:
        data = f.read(MAX_SIZE + 1)
    raw = data[len(HEADER) + 32 :]
    if (
        len(raw) < 12
        or len(data) > MAX_SIZE
        or not data.startswith(HEADER + hashlib.sha256(raw).digest())
    ):
        raise ValueError("Generated references failed verification")
    rows = np.frombuffer(raw, dtype="<f4", offset=12).reshape(-1, WIDTH + 1)
    return fit(rows, *struct.unpack_from("<fff", raw))


def bank_path() -> Path:
    return checkpoint(DET).parents[2] / FILENAME


def installed() -> bool:
    path = bank_path()
    return path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= MAX_SIZE


@lru_cache(maxsize=1)
def live_fit() -> RegionFit:
    return read_bank(bank_path())


def detect_trained(image: Any, threshold: float = 0) -> dict[str, Any]:
    from dataclasses import replace
    from time import monotonic

    from visioniq.ml.regions import regions

    start = monotonic()
    model = live_fit()
    ready = monotonic()
    data = regions(image)
    pooled = monotonic()
    detections = replace(model, minimum=max(model.minimum, threshold)).detect(
        data["boxes"], data["features"]
    )
    done = monotonic()
    return dict(
        detections=detections,
        count=len(detections),
        pre_ms=(ready - start) * 1000,
        inference_ms=(pooled - ready) * 1000,
        post_ms=(done - pooled) * 1000,
        total_ms=(done - start) * 1000,
    )
