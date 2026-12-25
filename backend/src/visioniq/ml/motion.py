"""Multi-object tracking by association: ByteTrack (Zhang et al., "ByteTrack: Multi-Object
Tracking by Associating Every Detection Box", ECCV 2022), implemented here from the paper.
Worker-only. The recovered implementation uses NumPy and a local assignment solver.

Per frame:

1. Every track (active and lost) is advanced by a constant-velocity Kalman filter over
   ``(centre x, centre y, aspect ratio, height)``.
2. **High-score** detections (``>= high_threshold``) are matched to active and lost tracks by IoU
   with the Hungarian algorithm (cost ``1 - IoU``, accepted below ``match_threshold``).
3. **Low-score** detections (``>= low_threshold``) are matched to the still-unmatched active
   tracks (accepted below 0.5): this recovers occluded objects whose score dropped.
4. Unmatched active tracks become *lost*; lost tracks older than ``lost_frames`` are removed.
5. New tentative tracks start from unmatched high-score detections (``>= high_threshold +
   0.1``); a tentative track that is not matched in the next frame is dropped.

Matching is class-aware: a detection never continues a track of another class. Reported boxes
are the matched detections' boxes, not the filter's estimates. Track IDs start at 1.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from visioniq.ml.types import Detection

_STD_POSITION: Final = 1.0 / 20
_STD_VELOCITY: Final = 1.0 / 160

type Array = NDArray[np.float64]


class KalmanFilter:
    """Constant-velocity model over ``(cx, cy, a, h)`` and their velocities (8 states)."""

    def __init__(self) -> None:
        self._motion = np.eye(8)
        for i in range(4):
            self._motion[i, 4 + i] = 1.0
        self._update = np.eye(4, 8)

    def initiate(self, measurement: Array) -> tuple[Array, Array]:
        mean = np.r_[measurement, np.zeros(4)]
        h = measurement[3]
        std = [
            2 * _STD_POSITION * h,
            2 * _STD_POSITION * h,
            1e-2,
            2 * _STD_POSITION * h,
            10 * _STD_VELOCITY * h,
            10 * _STD_VELOCITY * h,
            1e-5,
            10 * _STD_VELOCITY * h,
        ]
        return mean, np.diag(np.square(std))

    def predict(self, mean: Array, covariance: Array) -> tuple[Array, Array]:
        h = mean[3]
        std = [_STD_POSITION * h, _STD_POSITION * h, 1e-2, _STD_POSITION * h]
        std += [_STD_VELOCITY * h, _STD_VELOCITY * h, 1e-5, _STD_VELOCITY * h]
        noise = np.diag(np.square(std))
        mean = self._motion @ mean
        covariance = self._motion @ covariance @ self._motion.T + noise
        return mean, covariance

    def update(self, mean: Array, covariance: Array, measurement: Array) -> tuple[Array, Array]:
        h = mean[3]
        std = [_STD_POSITION * h, _STD_POSITION * h, 1e-1, _STD_POSITION * h]
        projected_cov = self._update @ covariance @ self._update.T + np.diag(np.square(std))
        projected_mean = self._update @ mean
        gain = np.linalg.solve(projected_cov, (covariance @ self._update.T).T).T
        mean = mean + gain @ (measurement - projected_mean)
        covariance = covariance - gain @ projected_cov @ gain.T
        return mean, covariance


def to_xyah(box: Sequence[float]) -> Array:
    x1, y1, x2, y2 = box
    width, height = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
    return np.array([x1 + width / 2, y1 + height / 2, width / height, height], dtype=np.float64)


def to_xyxy(state: Array) -> Array:
    cx, cy, aspect, height = state[:4]
    height = max(height, 1e-6)
    width = max(aspect, 1e-6) * height
    return np.array([cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2])


def iou_matrix(a: Array, b: Array) -> Array:
    """IoU of every box in ``a`` (n, 4) with every box in ``b`` (m, 4), as xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    result: Array = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    return result


def linear_sum_assignment(cost: Array) -> tuple[list[int], list[int]]:
    """Rectangular minimum-cost assignment using primal-dual augmenting paths."""
    if len(cost) > cost.shape[1]:
        cols, rows = linear_sum_assignment(cost.T)
        return rows, cols
    n, m = cost.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, previous = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j = 0
        best = [float("inf")] * (m + 1)
        used = set()
        while p[j]:
            used.add(j)
            row = p[j]
            for k in range(1, m + 1):
                if k in used:
                    continue
                delta = float(cost[row - 1, k - 1] - u[row] - v[k])
                if delta < best[k]:
                    best[k], previous[k] = delta, j
            next_col = min((k for k in range(1, m + 1) if k not in used), key=best.__getitem__)
            step = best[next_col]
            for k in range(m + 1):
                if k in used:
                    u[p[k]] += step
                    v[k] -= step
                else:
                    best[k] -= step
            j = next_col
        while j:
            p[j] = p[previous[j]]
            j = previous[j]
    return [p[k] - 1 for k in range(1, m + 1) if p[k]], [k - 1 for k in range(1, m + 1) if p[k]]


def assign(cost: Array, threshold: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian assignment keeping pairs with ``cost < threshold``."""
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return [], list(range(rows)), list(range(cols))

    row_index, col_index = linear_sum_assignment(cost)
    matches = [
        (int(r), int(c))
        for r, c in zip(row_index, col_index, strict=True)
        if cost[r, c] < threshold
    ]
    matched_rows = {r for r, _ in matches}
    matched_cols = {c for _, c in matches}
    return (
        matches,
        [r for r in range(rows) if r not in matched_rows],
        [c for c in range(cols) if c not in matched_cols],
    )


class _State(Enum):
    TENTATIVE = 0
    ACTIVE = 1
    LOST = 2


@dataclass(slots=True)
class _Track:
    track_id: int
    class_id: int
    label: str
    mean: Array
    covariance: Array
    state: _State
    last_frame: int
    hits: int = 1
    box: Array = field(default_factory=lambda: np.zeros(4))
    score: float = 0.0


@dataclass(frozen=True, slots=True)
class TrackedBox:
    track_id: int
    class_id: int
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


class ByteTracker:
    def __init__(
        self,
        *,
        frame_rate: float = 30.0,
        high_threshold: float = 0.5,
        low_threshold: float = 0.1,
        match_threshold: float = 0.8,
        lost_seconds: float = 1.0,
    ) -> None:
        if not 0.0 < low_threshold <= high_threshold < 1.0:
            raise ValueError("thresholds must satisfy 0 < low <= high < 1")
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.match_threshold = match_threshold
        self.lost_frames = max(1, round(lost_seconds * frame_rate))
        self._kalman = KalmanFilter()
        self._tracks: list[_Track] = []
        self._next_id = 1
        self.frame = 0

    @property
    def active_count(self) -> int:
        return sum(track.state is _State.ACTIVE for track in self._tracks)

    def _cost(self, tracks: list[_Track], detections: list[Detection]) -> Array:
        boxes_t = np.array([to_xyxy(t.mean) for t in tracks]).reshape(-1, 4)
        boxes_d = np.array([[d.x1, d.y1, d.x2, d.y2] for d in detections]).reshape(-1, 4)
        cost: Array = 1.0 - iou_matrix(boxes_t, boxes_d)
        for i, track in enumerate(tracks):
            for j, detection in enumerate(detections):
                if detection.class_id != track.class_id:
                    cost[i, j] = 1.0
        return cost

    def _apply(self, track: _Track, detection: Detection) -> None:
        box = [detection.x1, detection.y1, detection.x2, detection.y2]
        track.mean, track.covariance = self._kalman.update(
            track.mean, track.covariance, to_xyah(box)
        )
        track.box = np.array(box)
        track.score = detection.score
        track.label = detection.label
        track.last_frame = self.frame
        track.hits += 1

    def update(self, detections: Sequence[Detection]) -> list[TrackedBox]:
        """Advance one frame; returns the confirmed tracks matched in this frame."""
        self.frame += 1
        for track in self._tracks:
            track.mean, track.covariance = self._kalman.predict(track.mean, track.covariance)
        high = [d for d in detections if d.score >= self.high_threshold]
        low = [d for d in detections if self.low_threshold <= d.score < self.high_threshold]
        pool = [t for t in self._tracks if t.state in (_State.ACTIVE, _State.LOST)]
        tentative = [t for t in self._tracks if t.state is _State.TENTATIVE]
        updated: list[_Track] = []

        matches, unmatched_tracks, unmatched_high = assign(
            self._cost(pool, high), self.match_threshold
        )
        for ti, di in matches:
            self._apply(pool[ti], high[di])
            pool[ti].state = _State.ACTIVE
            updated.append(pool[ti])
        remaining = [pool[i] for i in unmatched_tracks if pool[i].state is _State.ACTIVE]
        matches, unmatched_remaining, _ = assign(self._cost(remaining, low), 0.5)
        for ti, di in matches:
            self._apply(remaining[ti], low[di])
            updated.append(remaining[ti])
        for i in unmatched_remaining:
            remaining[i].state = _State.LOST

        leftover = [high[i] for i in unmatched_high]
        matches, unmatched_tentative, unmatched_new = assign(self._cost(tentative, leftover), 0.7)
        for ti, di in matches:
            self._apply(tentative[ti], leftover[di])
            tentative[ti].state = _State.ACTIVE
            updated.append(tentative[ti])
        dropped = {id(tentative[i]) for i in unmatched_tentative}

        for i in unmatched_new:
            detection = leftover[i]
            if detection.score < self.high_threshold + 0.1:
                continue
            box = [detection.x1, detection.y1, detection.x2, detection.y2]
            mean, covariance = self._kalman.initiate(to_xyah(box))
            track = _Track(
                track_id=self._next_id,
                class_id=detection.class_id,
                label=detection.label,
                mean=mean,
                covariance=covariance,
                state=_State.ACTIVE if self.frame == 1 else _State.TENTATIVE,
                last_frame=self.frame,
                box=np.array(box),
                score=detection.score,
            )
            self._next_id += 1
            self._tracks.append(track)
            if track.state is _State.ACTIVE:
                updated.append(track)

        self._tracks = [
            t
            for t in self._tracks
            if id(t) not in dropped
            and not (t.state is _State.LOST and self.frame - t.last_frame > self.lost_frames)
        ]
        return [
            TrackedBox(
                track_id=t.track_id,
                class_id=t.class_id,
                label=t.label,
                score=t.score,
                x1=float(t.box[0]),
                y1=float(t.box[1]),
                x2=float(t.box[2]),
                y2=float(t.box[3]),
            )
            for t in sorted(updated, key=lambda t: t.track_id)
            if t.state is _State.ACTIVE
        ]


def describe(tracker: ByteTracker) -> dict[str, Any]:
    return {
        "algorithm": "ByteTrack",
        "high_threshold": tracker.high_threshold,
        "low_threshold": tracker.low_threshold,
        "match_threshold": tracker.match_threshold,
        "lost_frames": tracker.lost_frames,
    }
